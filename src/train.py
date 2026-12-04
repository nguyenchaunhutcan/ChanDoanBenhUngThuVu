"""Training loop for BreakHis classifiers.

Usage::

    python -m src.train \
        --data-root data/BreaKHis_v1 \
        --backbone resnet50 \
        --task binary \
        --magnifications 40 100 200 400 \
        --epochs 30 \
        --batch-size 32 \
        --out models/resnet50_binary_all

Key design choices
------------------
* Patient-level splits are cached by data root, seed, task and split sizes.
* Class-balanced loss: ``WeightedRandomSampler`` from class frequencies in the
  TRAIN split. Histology datasets are skewed (BreakHis is ~2:1 malignant).
* AMP (fp16) is on by default when CUDA is available.
* Best checkpoint and early stopping use image-level validation accuracy,
  with lower validation loss breaking ties. Patient accuracy is also reported.
* ``last.pt`` and training history are saved after every completed epoch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from . import dataset as ds_mod
from .dataset import (
    BreakHisDataset, VALID_MAGNIFICATIONS, SUBTYPE_SPLIT_VERSION,
    patient_level_split, scan_directory, split_summary, to_dataframe,
)
from .models import SPECS, build_model
from .inference import predict_probabilities
from .stain_norm import MacenkoNormalizer
from .transforms import eval_transform, train_transform


# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    data_root: str
    out_dir: str
    backbone: str = "resnet50"
    task: str = "binary"
    magnifications: tuple[int, ...] = VALID_MAGNIFICATIONS
    epochs: int = 30
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    dropout: float = 0.2
    val_size: float = 0.15
    test_size: float = 0.15
    seed: int = 42
    num_workers: int = 4
    use_stain_norm: bool = True
    stain_ref: str | None = None
    use_amp: bool = True
    early_stop_patience: int = 8
    selection_metric: str = "image_acc"
    head_warmup_epochs: int = 0
    finetune_head_lr: float = 1e-4
    finetune_backbone_lr: float = 1e-5
    input_mode: str = "padded"


# -- data assembly -----------------------------------------------------------

def _load_or_build_splits(cfg: TrainConfig) -> dict[str, pd.DataFrame]:
    if not (0 < cfg.val_size < 1 and 0 < cfg.test_size < 1
            and cfg.val_size + cfg.test_size < 1):
        raise ValueError(
            "val_size and test_size must be positive and sum to less than 1. "
            "This training loop requires separate validation and test sets."
        )
    split_config = {
        "data_root": os.path.normcase(str(Path(cfg.data_root).resolve())),
        "seed": cfg.seed,
        "task": cfg.task,
        "val_size": cfg.val_size,
        "test_size": cfg.test_size,
    }
    if cfg.task == "subtype":
        split_config["algorithm"] = SUBTYPE_SPLIT_VERSION
    cache_key = hashlib.sha256(
        json.dumps(split_config, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    cache = Path(cfg.out_dir) / f"splits_seed{cfg.seed}_{cache_key}.parquet"
    if cache.exists():
        all_df = pd.read_parquet(cache)
        splits = {
            name: all_df[all_df["__split__"] == name].drop(columns="__split__")
                       .reset_index(drop=True)
            for name in ("train", "val", "test")
        }
        if cfg.task == "subtype":
            ds_mod._assert_no_patient_leakage(splits)
            if any(set(sub.subtype_label.unique()) != set(range(8))
                   for sub in splits.values()):
                raise ValueError("Cached subtype split does not cover all 8 classes")
        return splits

    print(f"[train] scanning {cfg.data_root} for BreakHis images …")
    records = scan_directory(cfg.data_root)
    if not records:
        raise FileNotFoundError(
            f"No BreakHis-formatted .png files found under {cfg.data_root}. "
            "Did you point --data-root at the BreaKHis_v1/ directory?"
        )
    df = to_dataframe(records)
    print(f"[train] parsed {len(df):,} images / {df['patient_id'].nunique()} patients")

    splits = patient_level_split(
        df,
        val_size=cfg.val_size,
        test_size=cfg.test_size,
        random_state=cfg.seed,
        stratify_on=cfg.task,
    )
    print(split_summary(splits).to_string(index=False))

    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([sub.assign(__split__=name) for name, sub in splits.items()]) \
        .to_parquet(cache, index=False)
    return splits


def _make_loaders(
    cfg: TrainConfig,
    splits: dict[str, pd.DataFrame],
    spec,
    stain_normalizer,
) -> tuple[DataLoader, DataLoader, DataLoader, BreakHisDataset]:
    t_train = train_transform(spec.input_size, spec.mean, spec.std, cfg.input_mode)
    t_eval  = eval_transform(spec.input_size, spec.mean, spec.std, cfg.input_mode)

    train_ds = BreakHisDataset(splits["train"], task=cfg.task,
                               magnifications=cfg.magnifications,
                               transform=t_train,
                               stain_normalizer=stain_normalizer,
                               return_meta=True)
    val_ds   = BreakHisDataset(splits["val"],   task=cfg.task,
                               magnifications=cfg.magnifications,
                               transform=t_eval,
                               stain_normalizer=stain_normalizer,
                               return_meta=True)
    test_ds  = BreakHisDataset(splits["test"],  task=cfg.task,
                               magnifications=cfg.magnifications,
                               transform=t_eval,
                               stain_normalizer=stain_normalizer,
                               return_meta=True)

    counts = train_ds.class_counts().astype(np.float64)
    counts[counts == 0] = 1
    class_weights = 1.0 / counts
    sample_weights = np.array(
        [class_weights[lbl] for lbl in train_ds.df[train_ds._label_col]],
        dtype=np.float64,
    )
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                              sampler=sampler, num_workers=cfg.num_workers,
                              pin_memory=True, drop_last=True,
                              collate_fn=_collate)
    val_loader   = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=True,
                              collate_fn=_collate)
    test_loader  = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=True,
                              collate_fn=_collate)
    return train_loader, val_loader, test_loader, train_ds


def _collate(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    metas = [b[2] for b in batch]
    return imgs, labels, metas


# -- training loop -----------------------------------------------------------

def _patient_accuracy(probs: np.ndarray, labels: np.ndarray, metas: list[dict]) -> float:
    """Average probability per patient → predict argmax → compare to label."""
    bucket: dict[str, list[np.ndarray]] = defaultdict(list)
    label_for: dict[str, int] = {}
    labels_seen: dict[str, set[int]] = defaultdict(set)
    for p, y, m in zip(probs, labels, metas):
        pid = m["patient_id"]
        bucket[pid].append(p)
        label_for[pid] = int(y)  # consistent within patient
        labels_seen[pid].add(int(y))
    correct = 0
    eligible = 0
    for pid, ps in bucket.items():
        if len(labels_seen[pid]) != 1:
            continue
        eligible += 1
        pred = int(np.mean(ps, axis=0).argmax())
        if pred == label_for[pid]:
            correct += 1
    return correct / max(1, eligible)


def _run_epoch(model, loader, *, optimizer, scaler, device, train: bool,
               trainable_modules=None):
    model.train(mode=train)
    if train and trainable_modules is not None:
        # Frozen features must also keep their BN buffers and stochastic layers
        # fixed. Only the selected final stages are active during fine-tuning.
        model.backbone.eval()
        for module in trainable_modules:
            module.train()
        for module in model.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    total_loss = 0.0
    total_n = 0
    all_probs: list[np.ndarray] = []
    all_labels: list[int] = []
    all_meta: list[dict] = []

    with torch.set_grad_enabled(train):
        for batch_index, (imgs, labels, metas) in enumerate(loader):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=scaler is not None):
                if imgs.ndim == 5:
                    if train:
                        raise ValueError("Training requires one random crop per image")
                    batch_probs = predict_probabilities(model, imgs)
                    loss = F.nll_loss(batch_probs.clamp_min(1e-12).log(), labels)
                else:
                    logits = model(imgs)
                    loss = F.cross_entropy(logits, labels)
                    batch_probs = F.softmax(logits.detach().float(), dim=1)

            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            total_n += imgs.size(0)
            probs = batch_probs.detach().cpu().numpy()
            all_probs.append(probs)
            all_labels.extend(labels.cpu().tolist())
            all_meta.extend(metas)
            if (batch_index + 1) % 50 == 0:
                print(f"[{'train' if train else 'eval'}] "
                      f"batch {batch_index + 1}/{len(loader)}", flush=True)

    probs_np = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, 1))
    labels_np = np.array(all_labels)
    img_acc = float((probs_np.argmax(1) == labels_np).mean()) if total_n else 0.0
    pat_acc = _patient_accuracy(probs_np, labels_np, all_meta) if total_n else 0.0
    macro_f1 = float(f1_score(labels_np, probs_np.argmax(1),
                             labels=list(range(probs_np.shape[1])),
                             average="macro", zero_division=0)) if total_n else 0.0
    return total_loss / max(1, total_n), img_acc, pat_acc, macro_f1


def _atomic_torch_save(checkpoint: dict, path: Path) -> None:
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def _selection_score(cfg: TrainConfig, metrics: dict) -> tuple[float, float]:
    key = "val_macro_f1" if cfg.selection_metric == "macro_f1" else "val_img_acc"
    return float(metrics[key]), -float(metrics["val_loss"])


def _training_phase(cfg: TrainConfig, epoch: int) -> str:
    if not cfg.head_warmup_epochs:
        return "full"
    return "head" if epoch < cfg.head_warmup_epochs else "finetune"


def _configure_stage(model, cfg: TrainConfig, phase: str):
    """Return optimizer, scheduler and active modules for the current stage."""
    if phase == "full":
        model.requires_grad_(True)
        groups = model.parameters()
        active_modules = None
        duration = cfg.epochs
    else:
        model.backbone.requires_grad_(False)
        model.head.requires_grad_(True)
        active_modules = []
        groups = [{"params": list(model.head.parameters()), "lr": cfg.lr}]
        duration = cfg.head_warmup_epochs
        if phase == "finetune":
            if cfg.backbone == "efficientnet_b3":
                active_modules = [model.backbone.blocks[-2:],
                                  model.backbone.conv_head, model.backbone.bn2]
            elif cfg.backbone == "resnet50":
                active_modules = [model.backbone.layer4]
            else:
                raise ValueError("Staged fine-tuning supports ResNet-50 and EfficientNet-B3")
            for module in active_modules:
                module.requires_grad_(True)
            groups[0]["lr"] = cfg.finetune_head_lr
            groups.append({"params": [p for p in model.backbone.parameters() if p.requires_grad],
                           "lr": cfg.finetune_backbone_lr})
            duration = cfg.epochs - cfg.head_warmup_epochs
    optimizer = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=duration)
    return optimizer, scheduler, active_modules


def _validate_resume_config(cfg: TrainConfig, saved: dict) -> None:
    """Reject resume attempts that would change the model or data semantics."""
    for key in ("backbone", "task", "magnifications", "dropout", "val_size",
                "test_size", "seed", "use_stain_norm", "stain_ref"):
        current = getattr(cfg, key)
        previous = saved.get(key)
        if key == "magnifications":
            current, previous = tuple(current), tuple(previous)
        if current != previous:
            raise ValueError(
                f"Cannot resume: {key} changed from {previous!r} to {current!r}"
            )
    if cfg.selection_metric != saved.get("selection_metric", "image_acc"):
        raise ValueError("Cannot change selection_metric when resuming")
    for key, default in (("head_warmup_epochs", 0), ("finetune_head_lr", 1e-4),
                         ("finetune_backbone_lr", 1e-5)):
        if getattr(cfg, key) != saved.get(key, default):
            raise ValueError(f"Cannot change {key} when resuming")
    if cfg.head_warmup_epochs and cfg.epochs != saved["epochs"]:
        raise ValueError("Cannot change total epochs of a staged run when resuming")
    if cfg.input_mode != saved.get("input_mode", "padded"):
        raise ValueError("Cannot change input_mode when resuming")


def _restore_rng_state(checkpoint: dict) -> None:
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"])
    if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])


def train(cfg: TrainConfig, *, resume_from: str | Path | None = None) -> dict:
    if cfg.selection_metric not in {"image_acc", "macro_f1"}:
        raise ValueError("selection_metric must be image_acc or macro_f1")
    if cfg.epochs < 1 or cfg.early_stop_patience < 1:
        raise ValueError("epochs and early_stop_patience must be at least 1")
    if not 0 <= cfg.head_warmup_epochs < cfg.epochs:
        raise ValueError("head_warmup_epochs must be in [0, epochs)")
    if min(cfg.lr, cfg.finetune_head_lr, cfg.finetune_backbone_lr) <= 0:
        raise ValueError("Learning rates must be positive")
    if cfg.head_warmup_epochs and cfg.backbone not in {"resnet50", "efficientnet_b3"}:
        raise ValueError("Staged fine-tuning supports ResNet-50 and EfficientNet-B3")
    if cfg.input_mode not in {"padded", "crop3"}:
        raise ValueError("input_mode must be padded or crop3")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2, default=str)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resume_checkpoint = None
    if resume_from is not None:
        resume_from = Path(resume_from)
        resume_checkpoint = torch.load(resume_from, map_location="cpu",
                                       weights_only=False)
        _validate_resume_config(cfg, resume_checkpoint["config"])

    splits = _load_or_build_splits(cfg)

    stain_norm = None
    if cfg.use_stain_norm:
        if cfg.stain_ref:
            stain_norm = MacenkoNormalizer.from_image_path(cfg.stain_ref)
            print(f"[train] fitted Macenko normalizer to {cfg.stain_ref}")
        else:
            stain_norm = MacenkoNormalizer()
            print("[train] using Macenko default reference (no --stain-ref given)")

    num_classes = 2 if cfg.task == "binary" else 8
    model, spec = build_model(cfg.backbone, num_classes,
                              pretrained=resume_checkpoint is None,
                              dropout=cfg.dropout)
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["state_dict"])
    model = model.to(device)

    train_loader, val_loader, test_loader, train_ds = _make_loaders(
        cfg, splits, spec, stain_norm,
    )
    if not all(len(loader) for loader in (train_loader, val_loader, test_loader)):
        raise ValueError(
            "Train, validation and test loaders must each contain a batch. "
            "Check magnifications, split sizes and batch_size."
        )
    print("[train] images used after magnification filtering: "
          f"train={len(train_ds)}, val={len(val_loader.dataset)}, "
          f"test={len(test_loader.dataset)}")

    # Build the saved phase's parameter groups before restoring optimizer state.
    # A checkpoint at the last warmup epoch still contains the head optimizer;
    # the stage switch happens on the next iteration, including after resume.
    saved_epoch = int(resume_checkpoint["epoch"]) if resume_checkpoint else 0
    phase = _training_phase(cfg, saved_epoch)
    optimizer, scheduler, active_modules = _configure_stage(model, cfg, phase)
    scaler = torch.cuda.amp.GradScaler() if (cfg.use_amp and device.type == "cuda") else None

    best_pat_acc = -1.0
    best_score = (-float("inf"), -float("inf"))
    best_epoch = -1
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    history_path = out_dir / "history.csv"
    history = []
    patience = 0
    start_epoch = 0

    if resume_checkpoint is not None:
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        if cfg.epochs <= start_epoch:
            raise ValueError(
                f"--epochs must be greater than {start_epoch} when resuming"
            )
        if history_path.exists():
            history = (pd.read_csv(history_path)
                       .query("epoch < @start_epoch")
                       .to_dict(orient="records"))

        if best_path.exists():
            saved_best = torch.load(best_path, map_location="cpu",
                                    weights_only=False)
            best_score = _selection_score(cfg, saved_best)
            best_epoch = int(saved_best["epoch"])
        elif history:
            best_row = max(history, key=lambda row: _selection_score(cfg, row))
            best_score = _selection_score(cfg, best_row)
            best_epoch = int(best_row["epoch"])
        if history:
            best_pat_acc = max(float(row["val_pat_acc"]) for row in history)
            patience_start = max(best_epoch, cfg.head_warmup_epochs - 1)
            patience = sum(int(row["epoch"]) > patience_start for row in history)

        has_training_state = all(
            key in resume_checkpoint
            for key in ("optimizer_state_dict", "scheduler_state_dict")
        )
        if has_training_state:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
            if scaler is not None and resume_checkpoint.get("scaler_state_dict"):
                scaler.load_state_dict(resume_checkpoint["scaler_state_dict"])
            _restore_rng_state(resume_checkpoint)
            print(f"[train] resumed full training state from {resume_from} "
                  f"at epoch {start_epoch}")
        else:
            # Older checkpoints only contain weights. Preserve the LR position,
            # but Adam moments cannot be reconstructed.
            resumed_lr = (float(history[-1]["lr"]) if history
                          else optimizer.param_groups[0]["lr"])
            for group in optimizer.param_groups:
                group["lr"] = resumed_lr
            scheduler.last_epoch = start_epoch
            scheduler._step_count = start_epoch + 1
            scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
            print(f"[train] resumed weights from legacy checkpoint {resume_from} "
                  f"at epoch {start_epoch}; optimizer state starts fresh")

    for epoch in range(start_epoch, cfg.epochs):
        next_phase = _training_phase(cfg, epoch)
        if next_phase != phase:
            phase = next_phase
            optimizer, scheduler, active_modules = _configure_stage(model, cfg, phase)
            patience = 0
        if cfg.head_warmup_epochs:
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"[train] epoch {epoch + 1}/{cfg.epochs}: phase={phase}, "
                  f"trainable_parameters={trainable}, "
                  f"learning_rates={[g['lr'] for g in optimizer.param_groups]}", flush=True)
        mode_kwargs = {"trainable_modules": active_modules} if cfg.head_warmup_epochs else {}
        t0 = time.time()
        tr_loss, tr_img, tr_pat, tr_f1 = _run_epoch(
            model, train_loader, optimizer=optimizer, scaler=scaler,
            device=device, train=True, **mode_kwargs,
        )
        va_loss, va_img, va_pat, va_f1 = _run_epoch(
            model, val_loader, optimizer=None, scaler=None,
            device=device, train=False,
        )
        scheduler.step()
        dt = time.time() - t0

        row = {
            "epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
            "train_loss": tr_loss, "train_img_acc": tr_img, "train_pat_acc": tr_pat,
            "val_loss": va_loss, "val_img_acc": va_img, "val_pat_acc": va_pat,
            "train_macro_f1": tr_f1, "val_macro_f1": va_f1,
            "secs": round(dt, 1),
            "phase": phase,
            "backbone_lr": (0.0 if phase == "head" else
                            optimizer.param_groups[-1]["lr"]),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(
            f"[ep {epoch:02d}] loss={tr_loss:.3f}/{va_loss:.3f}  "
            f"img_acc={tr_img:.3f}/{va_img:.3f}  pat_acc={tr_pat:.3f}/{va_pat:.3f}  "
            f"macro_f1={tr_f1:.3f}/{va_f1:.3f}  "
            f"({dt:.1f}s)"
        )

        if not np.isfinite([va_loss, va_img, va_pat, va_f1]).all():
            raise RuntimeError("Non-finite validation metrics; check training loss and inputs")
        best_pat_acc = max(best_pat_acc, va_pat)
        checkpoint = {
            "state_dict": model.state_dict(),
            "config": asdict(cfg),
            "spec": asdict(spec),
            "val_img_acc": va_img,
            "val_pat_acc": va_pat,
            "val_loss": va_loss,
            "val_macro_f1": va_f1,
            "selection_metric": f"val_{cfg.selection_metric}_then_val_loss",
            "epoch": epoch,
            "training_phase": phase,
        }
        training_checkpoint = {
            **checkpoint,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (torch.cuda.get_rng_state_all()
                               if torch.cuda.is_available() else None),
        }
        _atomic_torch_save(training_checkpoint, last_path)
        score = _selection_score(cfg, checkpoint)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            patience = 0
            _atomic_torch_save(checkpoint, best_path)
            print(f"[train] saved best.pt at epoch {epoch}: "
                  f"val_img_acc={va_img:.4f}, macro_f1={va_f1:.4f}, val_loss={va_loss:.4f}")
        else:
            patience += 1
            if epoch >= cfg.head_warmup_epochs and patience >= cfg.early_stop_patience:
                print(f"[train] early stopping at epoch {epoch} "
                      f"(best epoch={best_epoch}, "
                      f"{cfg.selection_metric}={best_score[0]:.4f}, "
                      f"val_loss={-best_score[1]:.4f})")
                break

    pd.DataFrame(history).to_csv(history_path, index=False)

    # Final test eval with the best checkpoint.
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    te_loss, te_img, te_pat, te_f1 = _run_epoch(
        model, test_loader, optimizer=None, scaler=None,
        device=device, train=False,
    )
    print(f"[test] loss={te_loss:.3f}  img_acc={te_img:.3f}  pat_acc={te_pat:.3f}")

    summary = {
        "selection_metric": f"val_{cfg.selection_metric}_then_val_loss",
        "best_epoch": best_epoch,
        "best_val_img_acc": ckpt["val_img_acc"],
        "best_val_macro_f1": ckpt.get("val_macro_f1"),
        "best_val_loss": -best_score[1],
        "selected_val_pat_acc": ckpt["val_pat_acc"],
        "best_val_pat_acc": best_pat_acc,
        "test_loss": te_loss,
        "test_img_acc": te_img,
        "test_pat_acc": te_pat,
        "test_macro_f1": te_f1,
        "epochs_run": len(history),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# -- CLI ---------------------------------------------------------------------

def _parse_args(argv: Sequence[str] | None = None) -> tuple[TrainConfig, str | None]:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", dest="out_dir", required=True)
    p.add_argument("--backbone", choices=list(SPECS), default="resnet50")
    p.add_argument("--task", choices=["binary", "subtype"], default="binary")
    p.add_argument("--magnifications", nargs="+", type=int,
                   default=list(VALID_MAGNIFICATIONS))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--head-warmup-epochs", type=int, default=0)
    p.add_argument("--finetune-head-lr", type=float, default=1e-4)
    p.add_argument("--finetune-backbone-lr", type=float, default=1e-5)
    p.add_argument("--input-mode", choices=["padded", "crop3"], default="padded")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-stain-norm", action="store_true")
    p.add_argument("--stain-ref", type=str, default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--early-stop-patience", type=int, default=8)
    p.add_argument("--selection-metric", choices=["image_acc", "macro_f1"],
                   default="image_acc")
    p.add_argument("--resume", default=None,
                   help="Checkpoint to resume (normally OUT/last.pt)")
    args = p.parse_args(argv)
    cfg = TrainConfig(
        data_root=args.data_root,
        out_dir=args.out_dir,
        backbone=args.backbone,
        task=args.task,
        magnifications=tuple(args.magnifications),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        head_warmup_epochs=args.head_warmup_epochs,
        finetune_head_lr=args.finetune_head_lr,
        finetune_backbone_lr=args.finetune_backbone_lr,
        input_mode=args.input_mode,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
        num_workers=args.num_workers,
        use_stain_norm=not args.no_stain_norm,
        stain_ref=args.stain_ref,
        use_amp=not args.no_amp,
        early_stop_patience=args.early_stop_patience,
        selection_metric=args.selection_metric,
    )
    return cfg, args.resume


if __name__ == "__main__":
    config, resume_path = _parse_args()
    train(config, resume_from=resume_path)
