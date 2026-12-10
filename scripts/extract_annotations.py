"""Convert hand-annotated count images into point labels on the original images.

Two annotation styles are supported:

* ``setaria``  - ImageJ "Multi-point" screenshots: every stoma is marked with a
  small pink filled dot (with a white cross and a pink number next to it). The
  screenshots include the ImageJ window chrome, so they are not pixel-aligned
  with the original micrographs.
* ``circles``  - Exported images where every stoma is circled in red
  (used for the Nicotiana benthamiana set). These are resized relative to the
  originals.

For each annotated image we
  1. detect the marker centres in the annotated image,
  2. register the annotated image to the original micrograph (ORB features +
     RANSAC similarity transform), and
  3. map the marker centres into original-image pixel coordinates.

Output: one CSV per dataset with columns ``image,x,y`` (pixel coordinates in
the original image) plus a ``manifest.csv`` listing every annotated image with
its stomata count. Optional QC overlays are written so the mapping can be
checked by eye.

Example
-------
python scripts/extract_annotations.py setaria \
    --annotated "raw/setaria stomata counts" \
    --originals "raw/setaria stomata 2-28-23" \
    --out data/setaria --qc qc/setaria
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi


# --------------------------------------------------------------------------- #
# Marker detection
# --------------------------------------------------------------------------- #
def detect_pink_dots(rgb: np.ndarray) -> np.ndarray:
    """Centres of ImageJ multi-point markers (pink filled dots)."""
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    pink = (r > 215) & (g > 135) & (g < 205) & (b > 135) & (b < 205) & (r - g > 45) & (np.abs(g - b) < 20)
    # Number labels use thin (~2 px) strokes; the dot is a ~10 px disk.
    # A morphological opening removes the text and keeps the dots.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(pink.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    lab, n = ndi.label(opened)
    if n == 0:
        return np.zeros((0, 2))
    idx = np.arange(1, n + 1)
    areas = ndi.sum(opened, lab, idx)
    cents = np.array(ndi.center_of_mass(opened, lab, idx))  # (row, col)
    keep = (areas >= 12) & (areas <= 400)
    return cents[keep][:, ::-1]  # -> (x, y)


def detect_black_dots(rgb: np.ndarray) -> np.ndarray:
    """Centres of black multi-point markers (used on a few contrast-enhanced
    Setaria screenshots where ImageJ drew the points in black)."""
    gray = rgb.mean(axis=2)
    dark = (gray < 50).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    opened = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    lab, n = ndi.label(opened)
    if n == 0:
        return np.zeros((0, 2))
    idx = np.arange(1, n + 1)
    areas = ndi.sum(opened, lab, idx)
    cents = np.array(ndi.center_of_mass(opened, lab, idx))
    keep = (areas >= 30) & (areas <= 250)
    return cents[keep][:, ::-1]


def detect_imagej_points(rgb: np.ndarray) -> np.ndarray:
    pts = detect_pink_dots(rgb)
    return pts if len(pts) else detect_black_dots(rgb)


def _fit_circle(xs: np.ndarray, ys: np.ndarray):
    """Algebraic least-squares circle fit (works for partial arcs)."""
    A = np.c_[2 * xs, 2 * ys, np.ones_like(xs)]
    bvec = xs ** 2 + ys ** 2
    (cx, cy, c), *_ = np.linalg.lstsq(A, bvec, rcond=None)
    rad = np.sqrt(max(c + cx ** 2 + cy ** 2, 0))
    return cx, cy, rad


def detect_red_circles(rgb: np.ndarray) -> np.ndarray:
    """Centres of red hand-drawn circles."""
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    red = (r > 170) & (r - np.maximum(g, b) > 100)
    red = cv2.dilate(red.astype(np.uint8), np.ones((3, 3), np.uint8))
    lab, n = ndi.label(red)
    pts = []
    for sl_i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        ys, xs = np.nonzero(lab[sl] == sl_i)
        if len(xs) < 40:
            continue
        ys = ys + sl[0].start
        xs = xs + sl[1].start
        cx, cy, rad = _fit_circle(xs.astype(float), ys.astype(float))
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        # Two touching circles merge into one component -> split with k-means.
        if rad > 1.6 * 13 and max(h, w) > 2.2 * min(h, w):
            k = int(round(max(h, w) / min(h, w)))
            data = np.c_[xs, ys].astype(np.float32)
            _, labels, _ = cv2.kmeans(data, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5), 5, cv2.KMEANS_PP_CENTERS)
            for j in range(k):
                m = labels.ravel() == j
                cx, cy, _ = _fit_circle(xs[m].astype(float), ys[m].astype(float))
                pts.append((cx, cy))
            continue
        pts.append((cx, cy))
    return np.array(pts).reshape(-1, 2)


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
def register(annot_gray: np.ndarray, orig_gray: np.ndarray):
    """Similarity transform mapping annotated-image coords -> original coords.

    Tries ORB first and falls back to SIFT when ORB finds too few inliers."""
    M, n = _register(annot_gray, orig_gray, cv2.ORB_create(nfeatures=8000), cv2.NORM_HAMMING)
    if n < 60:
        M2, n2 = _register(annot_gray, orig_gray, cv2.SIFT_create(nfeatures=8000), cv2.NORM_L2)
        if n2 > n:
            M, n = M2, n2
    return M, n


def _register(annot_gray, orig_gray, feat, norm):
    k1, d1 = feat.detectAndCompute(annot_gray, None)
    k2, d2 = feat.detectAndCompute(orig_gray, None)
    matcher = cv2.BFMatcher(norm)
    matches = matcher.knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.8 * n.distance]
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=5000)
    n_inl = int(inl.sum()) if inl is not None else 0
    return M, n_inl


def apply(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return pts
    return pts @ M[:, :2].T + M[:, 2]


# --------------------------------------------------------------------------- #
# File pairing
# --------------------------------------------------------------------------- #
def frame_number(name: str) -> int | None:
    """Pull the acquisition frame number (e.g. 0050 in 621-1_0050_TRANS.jpg)."""
    nums = re.findall(r"[-_](\d{3,4})(?=[-_.])", name)
    return int(nums[-1]) if nums else None


def pair_files(annot_dir: Path, orig_dir: Path, annot_glob: str):
    originals = {}
    for p in sorted(orig_dir.glob("*_TRANS.jpg")):
        n = frame_number(p.name)
        if n is not None:
            originals[n] = p
    pairs = []
    for a in sorted(annot_dir.glob(annot_glob)):
        n = frame_number(a.name)
        if n in originals:
            pairs.append((a, originals[n]))
        else:
            print(f"  ! no original found for {a.name}")
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("style", choices=["setaria", "circles"])
    ap.add_argument("--annotated", required=True, type=Path)
    ap.add_argument("--originals", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="output dataset folder")
    ap.add_argument("--qc", type=Path, help="folder for QC overlay images")
    ap.add_argument("--copy-images", action="store_true", help="copy originals into <out>/images")
    args = ap.parse_args()

    glob = "*-count.png" if args.style == "setaria" else "*_count.png"
    detect = detect_imagej_points if args.style == "setaria" else detect_red_circles
    pairs = pair_files(args.annotated, args.originals, glob)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.qc:
        args.qc.mkdir(parents=True, exist_ok=True)
    if args.copy_images:
        (args.out / "images").mkdir(exist_ok=True)

    rows, manifest = [], []
    for annot_p, orig_p in pairs:
        annot = cv2.cvtColor(cv2.imread(str(annot_p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        orig = cv2.imread(str(orig_p), cv2.IMREAD_GRAYSCALE)
        pts = detect(annot)
        M, n_inl = register(cv2.cvtColor(annot, cv2.COLOR_RGB2GRAY), orig)
        scale = float(np.hypot(*M[:, 0]))
        mapped = apply(M, pts)
        h, w = orig.shape
        inside = (mapped[:, 0] >= 0) & (mapped[:, 0] < w) & (mapped[:, 1] >= 0) & (mapped[:, 1] < h)
        mapped = mapped[inside]
        print(f"{orig_p.name:32s} markers={len(pts):4d} kept={len(mapped):4d} inliers={n_inl:5d} scale={scale:.3f}")
        if n_inl < 30:
            print("  ! weak registration - check QC image")
        for x, y in mapped:
            rows.append((orig_p.name, round(float(x), 1), round(float(y), 1)))
        manifest.append((orig_p.name, len(mapped), n_inl, round(scale, 4)))
        if args.copy_images:
            shutil.copy2(orig_p, args.out / "images" / orig_p.name)
        if args.qc:
            vis = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)
            for x, y in mapped:
                cv2.circle(vis, (int(x), int(y)), 18, (0, 0, 255), 3)
            cv2.putText(vis, f"n={len(mapped)}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 4)
            cv2.imwrite(str(args.qc / (orig_p.stem + "_qc.jpg")), cv2.resize(vis, (w // 2, h // 2)))

    with open(args.out / "points.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "x", "y"])
        wr.writerows(rows)
    with open(args.out / "manifest.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "count", "registration_inliers", "scale"])
        wr.writerows(manifest)
    print(f"\n{len(manifest)} images, {len(rows)} stomata -> {args.out}")


if __name__ == "__main__":
    main()
