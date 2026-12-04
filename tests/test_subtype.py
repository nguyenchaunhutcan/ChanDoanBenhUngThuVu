import unittest
import warnings

import numpy as np

from src.dataset import (SUBTYPE_ORDER, parse_filename, to_dataframe,
                         patient_level_split, _assert_no_patient_leakage)
from src.evaluate import image_level_report, per_magnification_breakdown
from src.stain_norm import _od_to_rgb
from src.train import TrainConfig, _selection_score


def sample_dataframe():
    records = []
    for label, code in enumerate(SUBTYPE_ORDER):
        for patient in range(3 + label):
            for mag in (40, 100, 200, 400):
                binary = "B" if label < 4 else "M"
                records.append(parse_filename(
                    f"SOB_{binary}_{code}-14-{10000 + label * 100 + patient}-{mag}-001.png"))
    return to_dataframe(records)


class SubtypeSplitTests(unittest.TestCase):
    def test_rare_classes_covered_without_patient_leakage(self):
        df = sample_dataframe()
        splits = patient_level_split(df, stratify_on="subtype")
        _assert_no_patient_leakage(splits)
        self.assertEqual(sum(map(len, splits.values())), len(df))
        for split in splits.values():
            self.assertEqual(set(split.subtype_label), set(range(8)))
            self.assertTrue((split.groupby("patient_id").magnification.nunique() == 4).all())
            self.assertEqual(split[split.subtype == "A"].patient_id.nunique(), 1)
        again = patient_level_split(df.sample(frac=1, random_state=4), stratify_on="subtype")
        for name in splits:
            self.assertEqual(set(splits[name].patient_id), set(again[name].patient_id))

    def test_insufficient_patients_raises_instead_of_leaking(self):
        df = sample_dataframe()
        df = df[df.patient_id != "14-10002"]
        with self.assertRaisesRegex(ValueError, "at least 3"):
            patient_level_split(df, stratify_on="subtype")

    def test_shared_identifier_is_kept_wholly_in_train(self):
        df = sample_dataframe()
        dc_id = df[df.subtype == "DC"].patient_id.iloc[0]
        lc_id = df[df.subtype == "LC"].patient_id.iloc[0]
        df.loc[df.patient_id == lc_id, "patient_id"] = dc_id
        splits = patient_level_split(df, stratify_on="subtype")
        self.assertEqual(len(splits["train"][splits["train"].patient_id == dc_id]), 8)
        self.assertFalse((splits["val"].patient_id == dc_id).any())
        self.assertFalse((splits["test"].patient_id == dc_id).any())
        _assert_no_patient_leakage(splits)

    def test_missing_class_in_subgroup_report_still_has_eight_rows(self):
        probs = np.eye(8)[[0, 0, 4]]
        labels = np.array([0, 0, 4])
        report = image_level_report(probs, labels, task="subtype")
        self.assertEqual(np.array(report["confusion_matrix"]).shape, (8, 8))
        self.assertEqual(report["per_class"]["PC"]["support"], 0)
        self.assertAlmostEqual(report["macro_f1"], 2 / 8)
        metas = [dict(patient_id=f"p{i}", magnification=40) for i in range(3)]
        self.assertEqual(len(per_magnification_breakdown(probs, labels, metas, task="subtype")), 1)

    def test_macro_f1_selection_can_prefer_lower_accuracy(self):
        cfg = TrainConfig(data_root="unused", out_dir="unused", selection_metric="macro_f1")
        a = dict(val_img_acc=0.9, val_macro_f1=0.5, val_loss=0.2)
        b = dict(val_img_acc=0.8, val_macro_f1=0.7, val_loss=0.3)
        self.assertGreater(_selection_score(cfg, b), _selection_score(cfg, a))

    def test_extreme_optical_density_is_clipped_without_overflow(self):
        od = np.array([-1000, -0.1, 0, 1, 1000.0])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            rgb = _od_to_rgb(od)
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(rgb[0], 255)
        self.assertEqual(rgb[-1], 0)
