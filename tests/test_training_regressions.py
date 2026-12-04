"""Regression checks for checkpoint selection and split cache isolation.

Run from the project root: python -m unittest discover -s tests -v
"""
import contextlib
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

from src.dataset import parse_filename
from src.models import SPECS
from src.train import TrainConfig, _load_or_build_splits, train


class DummyLoader(list):
    def __init__(self):
        super().__init__([None])
        self.dataset = [None]


class CheckpointSelectionTests(unittest.TestCase):
    def run_training(self, directory, validation, patience=8):
        cfg = TrainConfig(data_root="unused", out_dir=directory,
                          epochs=len(validation), use_stain_norm=False,
                          use_amp=False, early_stop_patience=patience)
        model = torch.nn.Linear(1, 2)
        epoch = -1
        tested_epochs = []
        loaders = [DummyLoader() for _ in range(3)]

        def run_epoch(model, loader, *, optimizer, scaler, device, train):
            nonlocal epoch
            if train:
                epoch += 1
                optimizer.zero_grad()
                model(torch.ones(1, 1, device=device)).sum().backward()
                optimizer.step()
                with torch.no_grad():
                    model.weight.fill_(epoch)
                return 0.5, 0.8, 1.0, 0.8
            if loader is loaders[1]:
                loss, accuracy = validation[epoch]
                return loss, accuracy, 1.0, accuracy
            tested_epochs.append(int(model.weight[0, 0].item()))
            return 0.4, 0.85, 1.0, 0.85

        with patch("src.train.build_model", return_value=(model, SPECS["resnet50"])), \
             patch("src.train._load_or_build_splits", return_value={}), \
             patch("src.train._make_loaders", return_value=(*loaders, [None])), \
             patch("src.train._run_epoch", side_effect=run_epoch), \
             contextlib.redirect_stdout(io.StringIO()):
            summary = train(cfg)
        best = torch.load(Path(directory) / "best.pt", map_location="cpu", weights_only=False)
        last = torch.load(Path(directory) / "last.pt", map_location="cpu", weights_only=False)
        history = pd.read_csv(Path(directory) / "history.csv")
        return summary, best, last, history, tested_epochs

    def test_patient_accuracy_plateau_does_not_keep_epoch_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, best, last, history, tested = self.run_training(
                directory, [(0.2818, 0.8900), (0.2082, 0.9318), (0.2294, 0.9156)]
            )
        self.assertEqual(best["epoch"], 1)
        self.assertEqual(last["epoch"], 2)
        self.assertEqual(tested, [1])
        self.assertEqual(summary["best_epoch"], 1)
        self.assertEqual(summary["epochs_run"], 3)
        self.assertEqual(len(history), 3)
        self.assertAlmostEqual(best["val_img_acc"], 0.9318)
        self.assertEqual(best["val_pat_acc"], 1.0)

    def test_lower_loss_breaks_accuracy_tie_and_resets_patience(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, best, last, history, tested = self.run_training(
                directory, [(0.3, 0.9), (0.2, 0.9), (0.25, 0.9), (0.15, 0.9)], patience=2
            )
        self.assertEqual(best["epoch"], 3)
        self.assertEqual(summary["epochs_run"], 4)
        self.assertEqual(tested, [3])

    def test_lower_accuracy_does_not_win_even_with_lower_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, best, last, history, tested = self.run_training(
                directory, [(0.3, 0.9), (0.2, 0.89), (0.1, 0.88), (0.05, 0.95)], patience=2
            )
        self.assertEqual(best["epoch"], 0)
        self.assertEqual(last["epoch"], 2)
        self.assertEqual(summary["epochs_run"], 3)
        self.assertEqual(len(history), 3)
        self.assertEqual(tested, [0])

    def test_resume_appends_history_and_restores_full_state(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = TrainConfig(data_root="unused", out_dir=directory, epochs=2,
                              use_stain_norm=False, use_amp=False)
            loaders = [DummyLoader() for _ in range(3)]

            def new_model(*args, **kwargs):
                model = torch.nn.Linear(1, 2)
                with torch.no_grad():
                    model.weight.zero_()
                    model.bias.zero_()
                return model, SPECS["resnet50"]

            def run_epoch(model, loader, *, optimizer, scaler, device, train):
                if train:
                    optimizer.zero_grad()
                    model(torch.ones(1, 1, device=device)).sum().backward()
                    optimizer.step()
                    with torch.no_grad():
                        model.weight.add_(1)
                    return 0.5, 0.8, 1.0, 0.8
                weight = float(model.weight[0, 0].item())
                accuracy = min(0.99, weight / 10 + 0.5)
                return 1.0 / (weight + 2), accuracy, 1.0, accuracy

            common_patches = (
                patch("src.train.build_model", side_effect=new_model),
                patch("src.train._load_or_build_splits", return_value={}),
                patch("src.train._make_loaders", return_value=(*loaders, [None])),
                patch("src.train._run_epoch", side_effect=run_epoch),
            )
            with common_patches[0], common_patches[1], common_patches[2], \
                 common_patches[3], contextlib.redirect_stdout(io.StringIO()):
                train(cfg)

            checkpoint_path = Path(directory) / "last.pt"
            first = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.assertIn("optimizer_state_dict", first)
            self.assertIn("scheduler_state_dict", first)

            resumed_cfg = replace(cfg, epochs=4)
            common_patches = (
                patch("src.train.build_model", side_effect=new_model),
                patch("src.train._load_or_build_splits", return_value={}),
                patch("src.train._make_loaders", return_value=(*loaders, [None])),
                patch("src.train._run_epoch", side_effect=run_epoch),
            )
            output = io.StringIO()
            with common_patches[0], common_patches[1], common_patches[2], \
                 common_patches[3], contextlib.redirect_stdout(output):
                summary = train(resumed_cfg, resume_from=checkpoint_path)

            last = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            history = pd.read_csv(Path(directory) / "history.csv")
            self.assertIn("resumed full training state", output.getvalue())
            self.assertEqual(last["epoch"], 3)
            self.assertEqual(history.epoch.tolist(), [0, 1, 2, 3])
            self.assertEqual(summary["epochs_run"], 4)


class SplitCacheTests(unittest.TestCase):
    def test_cache_isolated_by_split_sizes_root_and_task(self):
        records = [parse_filename(f"SOB_{'B' if i % 2 == 0 else 'M'}_"
                                  f"{'A' if i % 2 == 0 else 'DC'}-14-{10000+i}-40-001.png")
                   for i in range(40)]
        with tempfile.TemporaryDirectory() as directory:
            cfg = TrainConfig(data_root=str(Path(directory) / "dataset"), out_dir=directory)
            legacy = Path(directory) / "splits_seed42.parquet"
            legacy.write_bytes(b"legacy cache must not be overwritten")
            with patch("src.train.scan_directory", return_value=records) as scan, \
                 contextlib.redirect_stdout(io.StringIO()):
                original = _load_or_build_splits(cfg)
                cached = _load_or_build_splits(cfg)
                self.assertEqual(scan.call_count, 1)
                for name in original:
                    pd.testing.assert_frame_equal(original[name], cached[name])
                changed = _load_or_build_splits(replace(cfg, val_size=0.25))
                self.assertGreater(len(changed["val"]), len(original["val"]))
                _load_or_build_splits(replace(cfg, data_root=str(Path(directory) / "other")))
                _load_or_build_splits(replace(cfg, test_size=0.25))
                self.assertEqual(scan.call_count, 4)
            self.assertEqual(len(list(Path(directory).glob("splits_seed42_*.parquet"))), 4)
            self.assertEqual(legacy.read_bytes(), b"legacy cache must not be overwritten")
            patients = [set(original[name].patient_id) for name in ("train", "val", "test")]
            self.assertFalse(patients[0] & patients[1] or patients[0] & patients[2] or patients[1] & patients[2])

    def test_invalid_ratios_are_rejected_before_cache_read(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = TrainConfig(data_root="unused", out_dir=directory)
            for val, test in [(0, 0.15), (0.15, 0), (0.6, 0.5), (-0.1, 0.15)]:
                with self.subTest(val=val, test=test), self.assertRaises(ValueError):
                    _load_or_build_splits(replace(cfg, val_size=val, test_size=test))


if __name__ == "__main__":
    unittest.main()
