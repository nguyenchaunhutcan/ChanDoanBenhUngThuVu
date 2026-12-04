"""Stage transitions, frozen feature behavior and resumable optimizer groups."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from torch import nn

from src.models import SPECS
from src.train import TrainConfig, _configure_stage, _run_epoch, train, _atomic_torch_save


class TinyBody(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.SiLU())
        self.blocks = nn.Sequential(*[nn.Sequential(nn.Conv2d(4, 4, 3, padding=1),
                          nn.BatchNorm2d(4), nn.SiLU()) for _ in range(3)])
        self.conv_head = nn.Conv2d(4, 4, 1)
        self.bn2 = nn.BatchNorm2d(4)

    def forward(self, x):
        return self.bn2(self.conv_head(self.blocks(self.stem(x)))).mean((2, 3))


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = TinyBody()
        self.head = nn.Linear(4, 2)

    def forward(self, x):
        return self.head(self.backbone(x))


class Loader(list):
    def __init__(self):
        torch.manual_seed(8)
        super().__init__([(torch.randn(4, 3, 8, 8), torch.tensor([0, 1, 0, 1]),
                           [{"patient_id": str(i)} for i in range(4)])])
        self.dataset = [None] * 4


class StagedTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.cfg = TrainConfig(data_root="unused", out_dir="unused", backbone="efficientnet_b3",
                               epochs=5, head_warmup_epochs=2, use_stain_norm=False,
                               use_amp=False, lr=.001, finetune_head_lr=.0001,
                               finetune_backbone_lr=.00001)

    def test_head_warmup_keeps_all_backbone_weights_and_buffers_fixed(self):
        model = TinyClassifier()
        before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
        head_before = model.head.weight.detach().clone()
        optimizer, _, active = _configure_stage(model, self.cfg, "head")
        _run_epoch(model, Loader(), optimizer=optimizer, scaler=None, device=torch.device("cpu"),
                   train=True, trainable_modules=active)
        for key, value in model.backbone.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)
        self.assertFalse(torch.equal(head_before, model.head.weight))

    def test_finetune_updates_only_selected_blocks_with_frozen_bn_statistics(self):
        model = TinyClassifier()
        before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
        optimizer, _, active = _configure_stage(model, self.cfg, "finetune")
        self.assertEqual([g["lr"] for g in optimizer.param_groups], [.0001, .00001])
        _run_epoch(model, Loader(), optimizer=optimizer, scaler=None, device=torch.device("cpu"),
                   train=True, trainable_modules=active)
        after = model.backbone.state_dict()
        for key in before:
            if key.startswith(("stem.", "blocks.0.")) or "running_" in key or "num_batches_tracked" in key:
                self.assertTrue(torch.equal(before[key], after[key]), key)
        self.assertFalse(torch.equal(before["conv_head.weight"], after["conv_head.weight"]))

    def test_resume_across_and_after_stage_transition_matches_continuous_training(self):
        for stopped_epoch in (1, 2):
            with self.subTest(stopped_epoch=stopped_epoch), tempfile.TemporaryDirectory() as directory:
                cfg = self.cfg
                cfg.out_dir = directory
                loaders = [Loader() for _ in range(3)]

                def build(*args, **kwargs):
                    return TinyClassifier(), SPECS["efficientnet_b3"]

                def interrupted_save(checkpoint, path):
                    _atomic_torch_save(checkpoint, path)
                    if path.name == "last.pt" and checkpoint["epoch"] == stopped_epoch:
                        raise KeyboardInterrupt

                def execute(resume=None, interrupt=False):
                    with patch("src.train.build_model", side_effect=build), \
                         patch("src.train._load_or_build_splits", return_value={}), \
                         patch("src.train._make_loaders", return_value=(*loaders, [None] * 4)), \
                         patch("src.train._atomic_torch_save", side_effect=interrupted_save if interrupt else _atomic_torch_save), \
                         patch("src.train.torch.cuda.is_available", return_value=False), \
                         contextlib.redirect_stdout(io.StringIO()):
                        return train(cfg, resume_from=resume)

                execute()
                path = Path(directory) / "last.pt"
                continuous = torch.load(path, map_location="cpu", weights_only=False)
                # A fresh run's best/history must not leak into the interrupted run.
                (Path(directory) / "best.pt").unlink()
                (Path(directory) / "history.csv").unlink()
                with self.assertRaises(KeyboardInterrupt):
                    execute(interrupt=True)
                interrupted = torch.load(path, map_location="cpu", weights_only=False)
                self.assertEqual(interrupted["training_phase"], "head" if stopped_epoch == 1 else "finetune")
                execute(resume=path)
                resumed = torch.load(path, map_location="cpu", weights_only=False)
                self.assertEqual(resumed["training_phase"], "finetune")
                self.assertEqual(len(resumed["optimizer_state_dict"]["param_groups"]), 2)
                self.assertEqual(resumed["scheduler_state_dict"]["last_epoch"], 3)
                for key in continuous["state_dict"]:
                    self.assertTrue(torch.equal(continuous["state_dict"][key], resumed["state_dict"][key]), key)
                history = pd.read_csv(Path(directory) / "history.csv")
                self.assertEqual(history.epoch.tolist(), [0, 1, 2, 3, 4])
                self.assertEqual(history.phase.tolist(), ["head", "head", "finetune", "finetune", "finetune"])


if __name__ == "__main__":
    unittest.main()
