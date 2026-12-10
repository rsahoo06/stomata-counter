"""Evaluate a trained model on held-out images.

# test split of the training data (stored in the checkpoint / <run>/splits.json)
python -m stomata_counter.evaluate --ckpt runs/setaria/best.pt --split test

# every image of another dataset (e.g. cross-species)
python -m stomata_counter.evaluate --ckpt runs/setaria/best.pt --data data/nicotiana
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .data import load_dataset
from .infer import detect, get_device, load_model, match_points, summarize


def draw(image_path: Path, pred: np.ndarray, gt: np.ndarray, radius: float, out: Path):
    img = cv2.cvtColor(cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
    for x, y in gt:
        cv2.circle(img, (int(x), int(y)), 22, (0, 200, 0), 3)  # green = manual
    for x, y in pred:
        cv2.drawMarker(img, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 20, 3)  # red = model
    cv2.putText(img, f"manual {len(gt)}  model {len(pred)}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 4)
    cv2.imwrite(str(out), cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", choices=["train", "val", "test"], help="evaluate a split from <run>/splits.json")
    ap.add_argument("--data", type=Path, nargs="+", help="evaluate all images of these dataset folders")
    ap.add_argument("--threshold", type=float, help="override the threshold stored in the checkpoint")
    ap.add_argument("--scale", type=float, help="override the working scale stored in the checkpoint")
    ap.add_argument("--out", type=Path, help="folder for per-image CSV, metrics JSON and overlays")
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args(argv)

    device = get_device()
    model, cfg = load_model(args.ckpt, device)
    thr = args.threshold or cfg.get("threshold", 0.4)
    scale = args.scale or cfg.get("scale", 0.5)
    radius = cfg.get("radius", 25)

    samples = []
    if args.split:
        sp = args.ckpt.parent / "splits.json"
        splits = cfg.get("splits") or json.loads(sp.read_text())
        wanted = set(splits[args.split])
        for d in cfg["data"]:
            samples += [s for s in load_dataset(Path(d)) if f"{Path(d).name}/{s.image_path.name}" in wanted]
    for d in args.data or []:
        samples += load_dataset(d)
    if not samples:
        ap.error("nothing to evaluate: pass --split and/or --data")

    out = args.out or Path("results") / f"{args.ckpt.stem}_eval_{args.split or '_'.join(d.name for d in args.data)}"
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    rows = []
    for s in samples:
        pred, _ = detect(model, s.image_path, scale, thr, device, tta=not args.no_tta)
        tp, fp, fn = match_points(pred, s.points, radius)
        rows.append({"image": s.image_path.name, "gt": len(s.points), "pred": len(pred), "tp": tp, "fp": fp, "fn": fn})
        draw(s.image_path, pred, s.points, radius, out / "overlays" / (s.image_path.stem + ".jpg"))
        print(f"{s.image_path.name:32s} manual {len(s.points):4d}  model {len(pred):4d}  (tp {tp}, fp {fp}, fn {fn})")
    m = summarize(rows)
    m.update(threshold=thr, scale=scale)
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    print("\n" + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
