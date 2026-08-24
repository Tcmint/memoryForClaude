# Dense Landmarks from Synthetic RGB

Starter project for training a model that predicts dense landmarks from RGB
images using synthetic supervision.

## Goal

Train a model that takes an RGB image as input and predicts:
- a foreground mask
- dense landmark coordinates represented as a UV map (2 channels)

This repo starts with a simple U-Net baseline and a synthetic dataset loader.

## Project Structure

```
configs/
  train_baseline.yaml
data/
  README.md
src/
  data/
    synthetic_dataset.py
  models/
    simple_unet.py
  losses.py
  train.py
requirements.txt
```

## Expected Dataset Format

See `data/README.md` for details. At minimum, each sample should include:
- RGB image
- binary foreground mask
- dense UV map (`H x W x 2`) in float format

## Quick Start

1) Create and activate a Python environment.

2) Install dependencies:

```bash
pip install -r requirements.txt
```

3) Organize your synthetic data under:

```
data/synthetic/
```

4) Run training:

```bash
python -m src.train --config configs/train_baseline.yaml
```

## Notes

- This baseline intentionally keeps architecture and losses simple.
- Expand with stronger augmentation and domain randomization once pipeline is
  verified end-to-end.
