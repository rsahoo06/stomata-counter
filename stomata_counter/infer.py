"""Inference: image -> stomata coordinates, plus evaluation metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .data import load_image, normalize
from .model import StomataNet


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(ckpt_path: Path, device=None):
    device = device or get_device()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = StomataNet(pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    cfg = dict(ckpt.get("config", {}))
    if "splits" in ckpt:
        cfg["splits"] = ckpt["splits"]
    return model, cfg


@torch.no_grad()
def predict_heatmap(model, img: np.ndarray, device, tta: bool = True) -> np.ndarray:
    """img: float grey image in [0, 1] at working resolution. Returns probabilities."""
    h, w = img.shape
    ph, pw = (-h) % 32, (-w) % 32
    x = torch.from_numpy(normalize(img))[None, None].to(device)
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    flips = [(), (3,), (2,), (2, 3)] if tta else [()]
    out = 0
    for f in flips:
        xi = torch.flip(x, f) if f else x
        y = torch.sigmoid(model(xi))
        out = out + (torch.flip(y, f) if f else y)
    out = out / len(flips)
    return out[0, 0, :h, :w].float().cpu().numpy()


def find_peaks(hm: np.ndarray, threshold: float, min_dist: int = 4) -> np.ndarray:
    """Local maxima above threshold -> (N, 2) x, y."""
    t = torch.from_numpy(hm)[None, None]
    mx = F.max_pool2d(t, 2 * min_dist + 1, stride=1, padding=min_dist)
    peaks = ((t == mx) & (t >= threshold))[0, 0].numpy()
    ys, xs = np.nonzero(peaks)
    return np.c_[xs, ys].astype(np.float32)


def detect(model, image_path: Path, scale: float, threshold: float, device, tta=True):
    """Returns stomata centres in ORIGINAL image coordinates and the heatmap."""
    img = load_image(image_path, scale)
    hm = predict_heatmap(model, img, device, tta)
    pts = find_peaks(hm, threshold)
    return pts / scale, hm


def match_points(pred: np.ndarray, gt: np.ndarray, radius: float):
    """Hungarian matching within ``radius`` pixels. Returns (tp, fp, fn)."""
    if len(pred) == 0 or len(gt) == 0:
        return 0, len(pred), len(gt)
    d = np.linalg.norm(pred[:, None] - gt[None], axis=2)
    cost = np.where(d <= radius, d, 1e6)
    r, c = linear_sum_assignment(cost)
    tp = int((cost[r, c] < 1e6).sum())
    return tp, len(pred) - tp, len(gt) - tp


def summarize(per_image: list[dict]) -> dict:
    gt = np.array([r["gt"] for r in per_image], float)
    pr = np.array([r["pred"] for r in per_image], float)
    tp = sum(r["tp"] for r in per_image)
    fp = sum(r["fp"] for r in per_image)
    fn = sum(r["fn"] for r in per_image)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "images": len(per_image),
        "MAE": float(np.mean(np.abs(pr - gt))),
        "MAPE_%": float(np.mean(np.abs(pr - gt) / np.maximum(gt, 1)) * 100),
        "mean_bias": float(np.mean(pr - gt)),
        "r2": float(1 - np.sum((pr - gt) ** 2) / max(np.sum((gt - gt.mean()) ** 2), 1e-9)) if len(gt) > 1 else float("nan"),
        "precision": prec,
        "recall": rec,
        "F1": 2 * prec * rec / max(prec + rec, 1e-9),
    }
