# stomata-counter

Automatic detection and counting of stomata in brightfield leaf-epidermis
micrographs, trained on *Setaria* and *Nicotiana benthamiana* images.

A U-Net (ResNet-34 encoder, ImageNet-pretrained) predicts a heatmap with one
peak per stoma. Peaks above a tuned threshold are the detections, so every
image gets both a **count** and the **position of each stoma**. The positions
are drawn on an overlay image so you can check the result.

## Results

The test images were held out from training and threshold tuning.
A detection counts as correct when it lies within 25 px (full resolution) of a
manual mark.

| Model | Test images | Count error (MAE) | Count error (MAPE) | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| `models/setaria.pt` | 9 Setaria | 4.0 stomata | 3.9 % | 0.96 | 0.96 | 0.96 |
| `models/combined.pt` | 9 Setaria + 1 Nicotiana | 3.9 stomata | 3.9 % | 0.95 | 0.95 | 0.95 |

Manual counts are 85 to 156 stomata per Setaria image.

**Nicotiana:**

- The Setaria-only model transfers poorly. Across the 4 Nicotiana images it
  finds 39 % of the stomata (F1 0.47).
- The combined model trained on 2 Nicotiana images, used 1 to pick its
  threshold, and was tested on 1. On that test image it found 51 stomata
  where the manual count was 53.
- One test image is not a reliable estimate. Annotating more Nicotiana images
  is the most useful next step (see [Adding data](#adding-data)).

**Use `models/combined.pt` unless you only work with Setaria.**

## Install

```bash
git clone https://github.com/rsahoo32/stomata-counter.git
cd stomata-counter
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The code runs on an NVIDIA GPU (CUDA), an Apple Silicon GPU (MPS) or the CPU,
and picks one automatically. Inference takes about 1 s per image on an
Apple M-series GPU.

## Count stomata in new images

```bash
python -m stomata_counter.predict --ckpt models/combined.pt \
    --input "path/to/folder" --pattern "*_TRANS.jpg" --out results/my_run
```

Output in `results/my_run/`:

- `counts.csv`: one row per image with the stomata count.
- `points.csv`: x, y pixel position of every detected stoma.
- `overlays/`: each image with the detections circled.

Options:

- `--um-per-px 0.5`: also report stomata per mm². Use the pixel size of your
  objective and camera.
- `--threshold 0.2`: a higher value gives fewer false positives and more
  misses. The default was tuned on validation images.
- `--scale 0.4`: use this if your stomata look larger than in the training
  images, for example at a higher magnification. The default is 0.5, which
  means images are halved before detection.

The models were trained on 2048×1536 transmitted-light images
(`*_TRANS.jpg`). Other magnifications, stains or species may need `--scale`
or retraining.

## Reproduce training

```bash
# Setaria only
python -m stomata_counter.train --data data/setaria --out runs/setaria
# Setaria + Nicotiana
python -m stomata_counter.train --data data/setaria data/nicotiana --out runs/combined

python -m stomata_counter.evaluate --ckpt runs/combined/best.pt --split test
python -m stomata_counter.evaluate --ckpt runs/combined/best.pt --data data/nicotiana
python scripts/export_model.py runs/combined/best.pt models/combined.pt   # 49 MB fp16
```

About training:

- Each dataset is split 70 / 15 / 15 into train / validation / test images
  with a fixed seed. The split is saved in `runs/<name>/splits.json` and
  inside exported models.
- Training takes about 25 min on an Apple M-series GPU (25 epochs).
- The checkpoint with the best validation F1 is kept.
- Smaller datasets are oversampled so Nicotiana is not swamped by Setaria.

## Data

| Folder | Species | Images | Stomata marked |
|---|---|---|---|
| `data/setaria/` | *Setaria* (lines 621-x and AmCyan-x) | 57 | 6,795 |
| `data/nicotiana/` | *N. benthamiana* (242-4A-L7) | 4 | 241 |

Each dataset folder contains:

- `images/`: original `*_TRANS.jpg` micrographs.
- `points.csv`: `image,x,y`, one row per manually marked stoma, in
  original-image pixels.
- `manifest.csv`: per-image counts and registration quality.

The point labels were derived automatically from the hand-annotated images
with `scripts/extract_annotations.py`:

- **Setaria:** the annotations are ImageJ Multi-point screenshots. The script
  finds the pink markers (black on 3 images), aligns each screenshot to its
  original image with ORB/SIFT feature matching, and maps the markers across.
- **Nicotiana:** the annotations are red hand-drawn circles. The script fits
  a circle to each one and maps the centre back to the original image.

Every mapped point set was checked visually on overlays.

### Adding data

1. Mark stomata as before: ImageJ multi-point screenshots, or red circles on
   an exported image.
2. Run `scripts/extract_annotations.py` (see its `--help`) to create a new
   dataset folder, then look at the QC overlays it writes.
3. Retrain with `--data data/setaria data/nicotiana data/<new>`.

## Limitations

- Manual marks are not always at the stoma centre, so localisation is only
  evaluated to within 25 px.
- In one test image (621-1T_0073) the model found 16 more stomata than the
  manual count. Check whether those are missed manual marks or false
  positives before relying on per-image counts in similar images.
- Nicotiana performance rests on 4 annotated images from one leaf.

## Project layout

```
stomata_counter/   model, data loading, training, evaluation, prediction
scripts/           annotation extraction, model export
data/              images + point labels
models/            trained weights (setaria.pt, combined.pt)
```
