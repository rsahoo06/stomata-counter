"""Count stomata in new micrographs.

python -m stomata_counter.predict --ckpt models/setaria.pt --input path/to/images --out results/

Writes ``counts.csv`` (one row per image), ``points.csv`` (every detected
stoma) and, unless --no-overlays, an annotated JPEG per image.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from .infer import detect, get_device, load_model

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True, help="an image or a folder of images")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--threshold", type=float, help="detection threshold (default: value tuned during training)")
    ap.add_argument("--scale", type=float, help="working scale (default: training scale). Lower it if stomata "
                                                 "in your images look larger than in the training images.")
    ap.add_argument("--pattern", default="*", help="glob for files in --input, e.g. '*_TRANS.jpg'")
    ap.add_argument("--um-per-px", type=float, help="pixel size in micrometres, to report density per mm^2")
    ap.add_argument("--no-overlays", action="store_true")
    args = ap.parse_args(argv)

    device = get_device()
    model, cfg = load_model(args.ckpt, device)
    thr = args.threshold or cfg.get("threshold", 0.4)
    scale = args.scale or cfg.get("scale", 0.5)

    files = [args.input] if args.input.is_file() else sorted(
        p for p in args.input.glob(args.pattern) if p.suffix.lower() in EXTS)
    if not files:
        ap.error(f"no images found in {args.input}")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.no_overlays:
        (args.out / "overlays").mkdir(exist_ok=True)

    with open(args.out / "counts.csv", "w", newline="") as fc, open(args.out / "points.csv", "w", newline="") as fp:
        wc, wp = csv.writer(fc), csv.writer(fp)
        head = ["image", "count", "width_px", "height_px"]
        if args.um_per_px:
            head.append("stomata_per_mm2")
        wc.writerow(head)
        wp.writerow(["image", "x", "y"])
        for f in files:
            pts, _ = detect(model, f, scale, thr, device)
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            row = [f.name, len(pts), w, h]
            if args.um_per_px:
                area_mm2 = (w * args.um_per_px / 1000) * (h * args.um_per_px / 1000)
                row.append(round(len(pts) / area_mm2, 1))
            wc.writerow(row)
            wp.writerows([(f.name, round(float(x), 1), round(float(y), 1)) for x, y in pts])
            print(f"{f.name}: {len(pts)} stomata")
            if not args.no_overlays:
                for x, y in pts:
                    cv2.circle(img, (int(x), int(y)), 20, (0, 0, 255), 3)
                cv2.putText(img, f"n={len(pts)}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 4)
                cv2.imwrite(str(args.out / "overlays" / (f.stem + "_count.jpg")), img)
    print(f"\n{len(files)} images -> {args.out / 'counts.csv'}")


if __name__ == "__main__":
    main()
