# Synthetic Data Layout

Place synthetic training data under `data/synthetic/` with this structure:

```
data/synthetic/
  train/
    rgb/
      000001.png
      000002.png
    mask/
      000001.png
      000002.png
    uv/
      000001.npy
      000002.npy
  val/
    rgb/
    mask/
    uv/
```

## File Conventions

- `rgb/*.png`: RGB images, shape `H x W x 3`
- `mask/*.png`: binary foreground masks, shape `H x W`, values in `{0, 255}` or `{0,1}`
- `uv/*.npy`: dense UV targets, shape `H x W x 2`, float values typically in `[0, 1]`

All three modalities should share the same basename per sample
(e.g., `000123.png` and `000123.npy`).
