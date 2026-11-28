"""Image-only evaluation and four-source training data. All paths are configurable."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

SIZE = 224
SOURCES = ("P1", "P2", "P3", "P4")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[None, None]


def canonical_name(path):
    stem = Path(path).stem.lower()
    suffixes = ("_unique_soft", "_unique_hard", "_segmentation", "_ground_truth",
                "_groundtruth", "_soft", "_hard", "_mask", "_gt")
    while True:
        suffix = next((s for s in suffixes if stem.endswith(s)), None)
        if suffix is None:
            return stem
        stem = stem[:-len(suffix)]


def image_paths(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS
                   and not p.stem.lower().endswith(("_mask", "_segmentation", "_groundtruth")))
    if not paths:
        raise ValueError(f"No images in {folder}")
    return paths


def index_masks(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    result = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in EXTS | {".npy"}:
            key = canonical_name(p)
            if key in result:
                raise ValueError(f"Duplicate mask ID {key}: {result[key]}, {p}")
            result[key] = p
    return result


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def load_mask(path, hard=False):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        x = np.load(path, allow_pickle=False).squeeze()
    else:
        x = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if x is None:
        raise ValueError(f"Cannot read mask: {path}")
    if x.ndim == 3:
        x = cv2.cvtColor(x[:, :, :3], cv2.COLOR_BGR2GRAY) if x.shape[-1] >= 3 else x[:, :, 0]
    if x.ndim != 2:
        raise ValueError(f"Mask must be 2D: {path}")
    x = x.astype(np.float32)
    if not np.isfinite(x).all() or x.min() < 0:
        raise ValueError(f"Invalid mask values: {path}")
    if x.max() > 1:
        x /= 65535.0 if x.max() > 255 else 255.0
    x = np.clip(x, 0, 1)
    x = cv2.resize(x, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST if hard else cv2.INTER_LINEAR)
    return (x >= 0.5).astype(np.float32) if hard else x


def structural_quality(probability, regions):
    """Q = 1 - sum_r 4 n_r m_r (1-m_r)/(H W), using training pseudo-labels."""
    if probability.shape != regions.shape:
        raise ValueError("Pseudo-label/SLIC shape mismatch")
    _, inverse, counts = np.unique(regions.reshape(-1), return_inverse=True, return_counts=True)
    means = np.bincount(inverse, weights=probability.astype(np.float64).reshape(-1)) / counts
    return float(np.clip(1 - np.sum(4 * counts * means * (1 - means)) / probability.size, 0, 1))


class FourSourceISIC(Dataset):
    """Layout: train/images, train/pseudo/P1..P4, train/slic, test/images, test/masks."""
    def __init__(self, root, split="train", augment=False):
        if split not in ("train", "test"):
            raise ValueError("split must be train or test")
        self.root, self.split = Path(root), split
        self.augment = augment and split == "train"
        self.images = image_paths(self.root / split / "images")
        if split == "train":
            self.sources = [index_masks(self.root / "train/pseudo" / s) for s in SOURCES]
            indices = self.sources
        else:
            self.gt = index_masks(self.root / "test/masks")
            indices = [self.gt]
        image_keys = [canonical_name(p) for p in self.images]
        if len(set(image_keys)) != len(image_keys):
            raise ValueError("Duplicate image IDs")
        for path in self.images:
            key = canonical_name(path)
            if any(key not in index for index in indices):
                raise FileNotFoundError(f"Missing {split} mask for {path.name}")
            if split == "train" and not (self.root / "train/slic" / f"{path.stem}.npy").is_file():
                raise FileNotFoundError(f"Missing training SLIC map for {path.name}; run prepare.py")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        path = self.images[idx]
        rgb = read_rgb(path).astype(np.float32) / 255
        key = canonical_name(path)
        extra = {}
        if self.split == "train":
            labels = np.stack([load_mask(source[key], hard=(j == 3))
                               for j, source in enumerate(self.sources)])
            regions = np.load(self.root / "train/slic" / f"{path.stem}.npy", allow_pickle=False)
            if regions.shape != (SIZE, SIZE):
                raise ValueError(f"Wrong SLIC map shape for {path.name}")
            if self.augment:
                if np.random.rand() < 0.5:
                    rgb, labels, regions = np.flip(rgb, 1), np.flip(labels, 2), np.flip(regions, 1)
                if np.random.rand() < 0.5:
                    rgb, labels, regions = np.flip(rgb, 0), np.flip(labels, 1), np.flip(regions, 0)
            extra = {"pseudo": torch.from_numpy(labels.copy()).float(),
                     "region": torch.from_numpy(regions.astype(np.int64).copy())}
        else:
            extra = {"gt": torch.from_numpy(load_mask(self.gt[key], hard=True)[None].copy())}
        image = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy()).float()
        return {"image": image, "name": path.name, **extra}


def configured_module(root):
    """Adapt the clean path layout to the original training script's interface."""
    def dataset(split="train", augment=False):
        return FourSourceISIC(root, split, augment)
    return SimpleNamespace(FourSourceISIC=dataset)
