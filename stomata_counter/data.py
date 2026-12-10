"""Datasets: images + point annotations -> heatmap training targets."""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = 0.449  # grey-level mean/std of ImageNet, used for 1-channel input
IMAGENET_STD = 0.226


@dataclass
class Sample:
    image_path: Path
    points: np.ndarray  # (N, 2) x, y in original-image pixels
    dataset: str


def load_dataset(root: Path) -> list[Sample]:
    """Load ``<root>/manifest.csv``, ``<root>/points.csv`` and ``<root>/images``."""
    root = Path(root)
    pts = defaultdict(list)
    with open(root / "points.csv") as f:
        for row in csv.DictReader(f):
            pts[row["image"]].append((float(row["x"]), float(row["y"])))
    samples = []
    with open(root / "manifest.csv") as f:
        for row in csv.DictReader(f):
            name = row["image"]
            samples.append(Sample(root / "images" / name, np.array(pts[name], dtype=np.float32).reshape(-1, 2), root.name))
    return samples


def split(samples: list[Sample], val_frac: float, test_frac: float, seed: int = 0):
    """Deterministic image-level split."""
    rng = random.Random(seed)
    s = sorted(samples, key=lambda x: x.image_path.name)
    rng.shuffle(s)
    n_test = round(len(s) * test_frac)
    n_val = round(len(s) * val_frac)
    return s[n_test + n_val:], s[n_test:n_test + n_val], s[:n_test]


def load_image(path: Path, scale: float) -> np.ndarray:
    """Load as float32 grey image in [0, 1], resized by ``scale``."""
    im = Image.open(path).convert("L")
    if scale != 1.0:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def normalize(img: np.ndarray) -> np.ndarray:
    return (img - IMAGENET_MEAN) / IMAGENET_STD


def render_heatmap(points: np.ndarray, h: int, w: int, sigma: float) -> np.ndarray:
    """Gaussian peak (max = 1) at every point."""
    hm = np.zeros((h, w), dtype=np.float32)
    r = int(3 * sigma)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    for x, y in points:
        cx, cy = int(round(x)), int(round(y))
        g = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))  # peak exactly 1 at nearest pixel
        x0, x1 = max(cx - r, 0), min(cx + r + 1, w)
        y0, y1 = max(cy - r, 0), min(cy + r + 1, h)
        if x0 >= x1 or y0 >= y1:
            continue
        gs = g[y0 - (cy - r):y1 - (cy - r), x0 - (cx - r):x1 - (cx - r)]
        hm[y0:y1, x0:x1] = np.maximum(hm[y0:y1, x0:x1], gs)
    return hm


class CropDataset(Dataset):
    """Random augmented crops for training.

    ``scale`` is the working resolution relative to the original micrograph
    (0.5 = images are halved). Per-dataset scales let a species with larger
    stomata be brought to a similar apparent size.
    """

    def __init__(self, samples, scales: dict[str, float], crop: int = 384, sigma: float = 2.5,
                 crops_per_image: int = 16, scale_jitter: float = 0.15):
        self.samples = samples
        self.scales = scales
        self.crop = crop
        self.sigma = sigma
        self.cpi = crops_per_image
        self.jitter = scale_jitter
        self._cache: dict[Path, np.ndarray] = {}

    def __len__(self):
        return len(self.samples) * self.cpi

    def _full(self, s: Sample) -> np.ndarray:
        if s.image_path not in self._cache:
            self._cache[s.image_path] = np.asarray(Image.open(s.image_path).convert("L"))
        return self._cache[s.image_path]

    def __getitem__(self, i):
        s = self.samples[i // self.cpi]
        full = self._full(s)
        sc = self.scales.get(s.dataset, 0.5) * float(np.exp(np.random.uniform(-self.jitter, self.jitter)))
        # crop a window in original coordinates, then resize to crop x crop
        win = int(round(self.crop / sc))
        H, W = full.shape
        win = min(win, H, W)
        x0 = np.random.randint(0, W - win + 1)
        y0 = np.random.randint(0, H - win + 1)
        patch = Image.fromarray(full[y0:y0 + win, x0:x0 + win]).resize((self.crop, self.crop), Image.BILINEAR)
        img = np.asarray(patch, dtype=np.float32) / 255.0
        f = self.crop / win
        pts = (s.points - [x0, y0]) * f
        keep = (pts[:, 0] >= -5) & (pts[:, 0] < self.crop + 5) & (pts[:, 1] >= -5) & (pts[:, 1] < self.crop + 5)
        pts = pts[keep]

        # geometric aug: flips + 90 degree rotations
        if np.random.rand() < 0.5:
            img = img[:, ::-1]
            pts[:, 0] = self.crop - 1 - pts[:, 0]
        if np.random.rand() < 0.5:
            img = img[::-1, :]
            pts[:, 1] = self.crop - 1 - pts[:, 1]
        k = np.random.randint(4)
        for _ in range(k):  # rotate 90 deg counter-clockwise
            img = np.rot90(img)
            pts = np.c_[pts[:, 1], self.crop - 1 - pts[:, 0]]

        # photometric aug
        img = np.clip(img, 0, 1) ** float(np.exp(np.random.uniform(-0.4, 0.4)))
        img = (img - img.mean()) * np.random.uniform(0.7, 1.4) + img.mean() + np.random.uniform(-0.12, 0.12)
        if np.random.rand() < 0.3:
            img = img + np.random.normal(0, 0.02, img.shape)
        img = np.clip(img, 0, 1).astype(np.float32)

        hm = render_heatmap(pts, self.crop, self.crop, self.sigma)
        return torch.from_numpy(normalize(img)[None].copy()), torch.from_numpy(hm[None])
