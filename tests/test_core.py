"""Small synthetic checks; no research data, pretrained downloads or full training."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch import nn

import train
from saaur.data import FourSourceISIC, structural_quality
from saaur.loss import RPIAdaptiveCLoss
from saaur.model import RPIResUNet34


class TinyModel(nn.Module):
    """Exercise the training state machine without running a full ResNet training."""
    def __init__(self, **kwargs):
        super().__init__()
        self.seg = nn.Conv2d(3, 1, 1)
        self.unc = nn.Conv2d(4, 4, 1)

    def forward(self, image, pseudo=None):
        out = {"logits": self.seg(image)}
        if pseudo is not None:
            out["uncertainty_raw"] = self.unc(pseudo)
        return out


def make_data(root):
    rng = np.random.default_rng(7)
    for split in ("train", "test"):
        (root / split / "images").mkdir(parents=True)
        for i in range(2):
            name = f"{split}_{i}"
            image = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
            cv2.imwrite(str(root / split / "images" / f"{name}.png"), image)
            if split == "train":
                for j in range(1, 5):
                    folder = root / f"train/pseudo/P{j}"
                    folder.mkdir(parents=True, exist_ok=True)
                    value = rng.integers(0, 256, (224, 224), dtype=np.uint8)
                    if j == 4:
                        value = (value > 127).astype(np.uint8) * 255
                    cv2.imwrite(str(folder / f"{name}.png"), value)
                (root / "train/slic").mkdir(exist_ok=True)
                np.save(root / "train/slic" / f"{name}.npy", np.indices((224, 224))[0] // 16)
            else:
                (root / "test/masks").mkdir(exist_ok=True)
                cv2.imwrite(str(root / "test/masks" / f"{name}_segmentation.png"), np.zeros((224, 224), np.uint8))


class CoreChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_loss_gradient_and_decomposition(self):
        logits = torch.randn(2, 1, 8, 8, requires_grad=True)
        raw = torch.randn(2, 4, 8, 8, requires_grad=True)
        labels = torch.rand(2, 4, 8, 8)
        result = RPIAdaptiveCLoss()(logits, raw, labels, [0.4, 0.7, 1.0, 1.5])
        torch.testing.assert_close(result["total"], result["bce_weighted"] + result["uncertainty_term"])
        result["total"].backward()
        self.assertTrue(torch.isfinite(logits.grad).all() and torch.isfinite(raw.grad).all())

    def test_model_image_only_and_training_shapes(self):
        model = RPIResUNet34(pretrained=False).eval()
        with torch.no_grad():
            image = torch.rand(1, 3, 64, 64)
            self.assertEqual(set(model(image)), {"logits"})
            out = model(image, torch.rand(1, 4, 64, 64))
            self.assertEqual(out["logits"].shape, (1, 1, 64, 64))
            self.assertEqual(out["uncertainty_raw"].shape, (1, 4, 64, 64))

    def test_structural_quality_limits(self):
        regions = np.zeros((4, 4), np.int32)
        self.assertEqual(structural_quality(np.ones((4, 4)), regions), 1)
        self.assertEqual(structural_quality(np.full((4, 4), 0.5), regions), 0)

    def test_dataset_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_data(root)
            training, testing = FourSourceISIC(root), FourSourceISIC(root, "test")
            self.assertNotIn("gt", training[0])
            self.assertNotIn("pseudo", testing[0])
            self.assertEqual(training[0]["pseudo"].shape, (4, 224, 224))
            self.assertEqual(set(torch.unique(training[0]["pseudo"][3]).tolist()), {0, 1})

    def test_shared_e5_and_evaluation_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            make_data(root)
            argv = ["train.py", "--data-root", str(root), "--output", str(Path(tmp) / "out"),
                    "--epochs", "10", "--seeds", "42", "--workers", "0", "--batch-size", "2",
                    "--no-pretrained", "--no-amp", "--thresholds", "0.2", "0.3", "0.4"]
            with patch("sys.argv", argv), patch.object(train, "RPIResUNet34", TinyModel), patch("torch.cuda.is_available", return_value=False):
                train.main()
            base = Path(tmp) / "out/ISIC2018"
            for mode in ("C0", "C5"):
                folder = base / mode / "seed_42"
                with (folder / "logs/epoch_test_metrics.csv").open(encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual({int(r["epoch"]) for r in rows}, {5, 10} if mode == "C0" else {10})
                self.assertEqual(len(rows), 6 if mode == "C0" else 3)
            c0_e5 = torch.load(base / "C0/seed_42/checkpoints/shared_warmup_E5.pth", weights_only=False)
            c5_meta = json.loads((base / "C5/seed_42/calibration.json").read_text())
            self.assertEqual(c0_e5["epoch"], 5)
            self.assertFalse(c5_meta["GT_used_for_calibration"])
            self.assertEqual(c5_meta["n_train_images"], 2)
            self.assertEqual(set(c5_meta["c_final"]), {"P1", "P2", "P3", "P4"})
            self.assertTrue(all(0.4 <= c <= 1.5 for c in c5_meta["c_final"].values()))


if __name__ == "__main__":
    unittest.main()
