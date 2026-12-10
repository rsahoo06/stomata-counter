"""Train the stomata detector.

python -m stomata_counter.train --data data/setaria --out runs/setaria
python -m stomata_counter.train --data data/setaria data/nicotiana --out runs/combined
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import CropDataset, load_dataset, load_image, split
from .infer import find_peaks, get_device, match_points, predict_heatmap, summarize
from .model import StomataNet, focal_loss

THRESHOLDS = np.round(np.arange(0.05, 0.71, 0.05), 2)


def evaluate_heatmaps(model, samples, scale, device, radius, tta=False):
    """Returns per-threshold metrics for a list of samples."""
    model.eval()
    hms = [predict_heatmap(model, load_image(s.image_path, scale), device, tta) for s in samples]
    res = {}
    for t in THRESHOLDS:
        rows = []
        for s, hm in zip(samples, hms):
            p = find_peaks(hm, t) / scale
            tp, fp, fn = match_points(p, s.points, radius)
            rows.append({"gt": len(s.points), "pred": len(p), "tp": tp, "fp": fp, "fn": fn})
        res[float(t)] = summarize(rows)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", type=Path, required=True, help="dataset folders (see data/README.md)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scale", type=float, default=0.5, help="working resolution relative to the original images")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sigma", type=float, default=4.0, help="heatmap Gaussian sigma at working resolution")
    ap.add_argument("--radius", type=float, default=25,
                    help="match radius in original pixels (manual marks are not always at the stoma centre)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-oversample", type=int, default=10,
                    help="repeat images of smaller datasets (up to this factor) so each dataset is seen about equally")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    args.out.mkdir(parents=True, exist_ok=True)

    train, val, test = [], [], []
    for d in args.data:
        tr, va, te = split(load_dataset(d), args.val_frac, args.test_frac, args.seed)
        train += tr
        val += va
        test += te
    splits = {k: [s.image_path.parent.parent.name + "/" + s.image_path.name for s in v]
              for k, v in (("train", train), ("val", val), ("test", test))}
    (args.out / "splits.json").write_text(json.dumps(splits, indent=1))
    print(f"device={device}  train={len(train)} val={len(val)} test={len(test)} images")

    by_ds = {}
    for s in train:
        by_ds.setdefault(s.dataset, []).append(s)
    n_max = max(len(v) for v in by_ds.values())
    train_sampled = []
    for v in by_ds.values():
        train_sampled += v * max(1, min(args.max_oversample, round(n_max / len(v))))

    scales = {s.dataset: args.scale for s in train}
    ds = CropDataset(train_sampled, scales, crop=args.crop, sigma=args.sigma)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    persistent_workers=args.workers > 0, drop_last=True)

    model = StomataNet(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl), pct_start=0.1)

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config["data"] = [str(d) for d in args.data]
    best, history = None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            loss = focal_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        val_res = evaluate_heatmaps(model, val, args.scale, device, args.radius)
        # choose the threshold with the best F1; break ties with count MAE
        t_best = max(val_res, key=lambda t: (round(val_res[t]["F1"], 3), -val_res[t]["MAE"]))
        m = val_res[t_best]
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "threshold": t_best, **m})
        print(f"ep {epoch:3d} loss {np.mean(losses):.4f} | val thr {t_best:.2f} F1 {m['F1']:.3f} "
              f"MAE {m['MAE']:.2f} MAPE {m['MAPE_%']:.1f}% | {time.time() - t0:.0f}s", flush=True)
        score = (m["F1"], -m["MAE"])
        if best is None or score > best[0]:
            best = (score, epoch)
            config["threshold"] = t_best
            torch.save({"model": model.state_dict(), "config": config, "epoch": epoch}, args.out / "best.pt")
        (args.out / "history.json").write_text(json.dumps(history, indent=1))
    print(f"best epoch {best[1]}  (val F1 {best[0][0]:.3f}, MAE {-best[0][1]:.2f})")


if __name__ == "__main__":
    main()
