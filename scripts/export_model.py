"""Shrink a training checkpoint for distribution (fp16 weights, no optimizer state).

python scripts/export_model.py runs/setaria/best.pt models/setaria.pt
"""
import json
import sys
from pathlib import Path

import torch

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
ckpt = torch.load(src, map_location="cpu", weights_only=False)
ckpt["model"] = {k: (v.half() if v.is_floating_point() else v) for k, v in ckpt["model"].items()}
splits = src.parent / "splits.json"
if splits.exists():
    ckpt["splits"] = json.loads(splits.read_text())
dst.parent.mkdir(parents=True, exist_ok=True)
torch.save(ckpt, dst)
print(f"{dst}: {dst.stat().st_size / 1e6:.1f} MB")
