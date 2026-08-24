"""Training script for dense landmark prediction."""

import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.synthetic_dataset import SyntheticLandmarkDataset
from src.losses import landmark_loss
from src.models.simple_unet import SimpleUNet


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train_one_epoch(model, loader, optimizer, device, loss_cfg):
    model.train()
    running = {"mask_loss": 0.0, "uv_loss": 0.0, "total_loss": 0.0}

    for batch in tqdm(loader, desc="train", leave=False):
        rgb = batch["rgb"].to(device)
        mask = batch["mask"].to(device)
        uv = batch["uv"].to(device)

        optimizer.zero_grad()
        pred = model(rgb)
        loss, metrics = landmark_loss(
            pred, mask, uv,
            mask_weight=loss_cfg["mask_weight"],
            uv_weight=loss_cfg["uv_weight"],
        )
        loss.backward()
        optimizer.step()

        for k in running:
            running[k] += metrics[k]

    n = len(loader)
    return {k: v / n for k, v in running.items()}


@torch.no_grad()
def validate(model, loader, device, loss_cfg):
    model.eval()
    running = {"mask_loss": 0.0, "uv_loss": 0.0, "total_loss": 0.0}

    for batch in tqdm(loader, desc="val", leave=False):
        rgb = batch["rgb"].to(device)
        mask = batch["mask"].to(device)
        uv = batch["uv"].to(device)

        pred = model(rgb)
        _, metrics = landmark_loss(
            pred, mask, uv,
            mask_weight=loss_cfg["mask_weight"],
            uv_weight=loss_cfg["uv_weight"],
        )

        for k in running:
            running[k] += metrics[k]

    n = len(loader)
    return {k: v / n for k, v in running.items()}


def main():
    parser = argparse.ArgumentParser(description="Train dense landmark model")
    parser.add_argument("--config", default="configs/train_baseline.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds = SyntheticLandmarkDataset(cfg["data"]["train_dir"], cfg["data"]["image_size"])
    val_ds = SyntheticLandmarkDataset(cfg["data"]["val_dir"], cfg["data"]["image_size"])

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = SimpleUNet(
        in_channels=cfg["model"]["in_channels"],
        out_channels=cfg["model"]["out_channels"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])

    ckpt_dir = Path(cfg["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg["training"]["num_epochs"] + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, cfg["loss"])
        val_metrics = validate(model, val_loader, device, cfg["loss"])

        print(
            f"Epoch {epoch:03d} | "
            f"train loss={train_metrics['total_loss']:.4f} | "
            f"val loss={val_metrics['total_loss']:.4f}"
        )

        if epoch % cfg["training"]["save_every"] == 0:
            ckpt_path = ckpt_dir / f"epoch_{epoch:03d}.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
            }, ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
