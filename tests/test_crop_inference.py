"""Crop boundaries, per-image probability aggregation and legacy behavior."""
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from PIL import Image

from src.transforms import square_crop_boxes, eval_transform, train_transform
from src.inference import predict_probabilities
from src.evaluate import collect_predictions
from src.train import TrainConfig, _run_epoch, _validate_resume_config


class ProbabilityModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("logits", torch.tensor([[.99, .01], [.51, .49], [.001, .999]]).log())

    def forward(self, images):
        return self.logits[images[:, 0, 0, 0].long()]


class CropInferenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_landscape_portrait_and_square_crops_stay_inside_source(self):
        self.assertEqual(square_crop_boxes(700, 460), [(0, 0, 460, 460), (120, 0, 580, 460), (240, 0, 700, 460)])
        self.assertEqual(square_crop_boxes(460, 700), [(0, 0, 460, 460), (0, 120, 460, 580), (0, 240, 460, 700)])
        self.assertEqual(square_crop_boxes(32, 32), [(0, 0, 32, 32)] * 3)

    def test_eval_is_deterministic_and_does_not_add_white_borders(self):
        rgb = np.full((460, 700, 3), 110, dtype=np.uint8)
        transform = eval_transform(32, (0, 0, 0), (1, 1, 1), "crop3")
        first, second = [transform(image=rgb)["image"] for _ in range(2)]
        self.assertEqual(tuple(first.shape), (3, 3, 32, 32))
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.allclose(first, torch.full_like(first, 110 / 255)))
        old = eval_transform(32, (0, 0, 0), (1, 1, 1))(image=rgb)["image"]
        self.assertEqual(tuple(old.shape), (3, 32, 32))
        self.assertGreater(float(old.max()), .99)

    def test_train_crop_keeps_constant_image_free_of_artificial_borders(self):
        rgb = np.full((460, 700, 3), 110, dtype=np.uint8)
        transform = train_transform(32, (0, 0, 0), (1, 1, 1), "crop3")
        for _ in range(8):
            result = transform(image=rgb)["image"]
            self.assertEqual(tuple(result.shape), (3, 32, 32))
            for channel in result:
                self.assertLess(float(channel.max() - channel.min()), 1e-5)

    def test_probabilities_are_averaged_per_image_not_logits_or_extra_samples(self):
        model = ProbabilityModel()
        images = torch.tensor([0., 1., 2., 2., 2., 2.]).reshape(2, 3, 1, 1, 1)
        expected = torch.tensor([[(.99 + .51 + .001) / 3, (.01 + .49 + .999) / 3], [.001, .999]])
        probabilities = predict_probabilities(model, images)
        self.assertEqual(tuple(probabilities.shape), (2, 2))
        self.assertTrue(torch.allclose(probabilities, expected, atol=1e-6))
        self.assertEqual(int(probabilities[0].argmax()), 0)
        self.assertEqual(int(model.logits.mean(0).argmax()), 1)
        labels = torch.tensor([0, 1])
        metas = [{"patient_id": "one"}, {"patient_id": "two"}]
        collected, actual_labels, actual_meta = collect_predictions(model, [(images, labels, metas)], torch.device("cpu"))
        np.testing.assert_allclose(collected, expected.numpy(), atol=1e-6)
        self.assertEqual(actual_labels.tolist(), [0, 1])
        self.assertEqual(len(actual_meta), 2)
        loss, accuracy, patient_accuracy, f1 = _run_epoch(model, [(images, labels, metas)], optimizer=None,
            scaler=None, device=torch.device("cpu"), train=False)
        self.assertAlmostEqual(loss, (-math.log(float(expected[0, 0])) - math.log(.999)) / 2, places=6)
        self.assertEqual((accuracy, patient_accuracy, f1), (1., 1., 1.))

    def test_app_uses_aggregate_prediction_and_middle_view_for_gradcam(self):
        import app
        model = ProbabilityModel()
        cfg = TrainConfig(data_root="unused", out_dir="unused", input_mode="crop3", use_stain_norm=False)
        images = torch.tensor([0., 1., 2.]).reshape(3, 1, 1, 1).expand(3, 3, 1, 1)
        transform = lambda **kwargs: {"image": images}
        bundle = (model, cfg, dict(mean=(0, 0, 0), std=(1, 1, 1)), transform, None, model, None, torch.device("cpu"))
        with patch("app.load_bundle", return_value=bundle), patch("app.GradCAM") as cam:
            cam.return_value.__enter__.return_value.return_value = (np.zeros((1, 1)), 0)
            predict, _ = app.build_predict_fn("unused")
            scores, overlay = predict(Image.new("RGB", (4, 3)))
            cam_args, cam_kwargs = cam.return_value.__enter__.return_value.call_args
        self.assertAlmostEqual(max(scores.values()), (.99 + .51 + .001) / 3, places=6)
        self.assertEqual(cam_kwargs["class_idx"], 0)
        self.assertEqual(float(cam_args[0][0, 0, 0, 0]), 1.)
        self.assertEqual(overlay.size, (1, 1))

    def test_input_mode_cannot_change_when_resuming(self):
        cfg = TrainConfig(data_root="unused", out_dir="unused", input_mode="crop3")
        from dataclasses import asdict
        saved = asdict(cfg)
        saved["input_mode"] = "padded"
        with self.assertRaisesRegex(ValueError, "input_mode"):
            _validate_resume_config(cfg, saved)


if __name__ == "__main__":
    unittest.main()
