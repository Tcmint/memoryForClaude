"""Dataset loader for synthetic RGB + mask + UV supervision."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticLandmarkDataset(Dataset):
    """Loads synthetic samples with RGB, foreground mask, and dense UV map."""

    def __init__(self, root: str | Path, image_size: int = 256):
        self.root = Path(root)
        self.image_size = image_size

        self.rgb_dir = self.root / "rgb"
        self.mask_dir = self.root / "mask"
        self.uv_dir = self.root / "uv"

        if not self.rgb_dir.exists():
            raise FileNotFoundError(
                f"RGB directory not found: {self.rgb_dir}. "
                "See data/README.md for expected layout."
            )

        self.samples = sorted(self.rgb_dir.glob("*.png"))
        if not self.samples:
            raise FileNotFoundError(f"No RGB images found in {self.rgb_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        stem = self.samples[idx].stem

        rgb = cv2.cvtColor(cv2.imread(str(self.samples[idx])), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(self.mask_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        uv = np.load(self.uv_dir / f"{stem}.npy").astype(np.float32)

        rgb = cv2.resize(rgb, (self.image_size, self.image_size))
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        uv = cv2.resize(uv, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)

        rgb = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0).float()
        mask = (mask > 127).float()  # normalize to {0, 1}
        uv = torch.from_numpy(uv).permute(2, 0, 1)  # (2, H, W)

        return {"rgb": rgb, "mask": mask, "uv": uv, "stem": stem}
