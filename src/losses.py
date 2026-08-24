"""Loss functions for mask + UV dense landmark prediction."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def landmark_loss(
    pred: torch.Tensor,
    target_mask: torch.Tensor,
    target_uv: torch.Tensor,
    mask_weight: float = 1.0,
    uv_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute combined mask BCE + masked UV L1 loss.

    Args:
        pred: Model output (B, 3, H, W) — channel 0 = mask logit, 1-2 = UV.
        target_mask: Ground-truth mask (B, 1, H, W), values in {0, 1}.
        target_uv: Ground-truth UV map (B, 2, H, W).
        mask_weight: Weight for mask loss.
        uv_weight: Weight for UV loss.

    Returns:
        Total loss and a dict of individual loss values.
    """
    pred_mask = pred[:, :1]
    pred_uv = pred[:, 1:]

    mask_loss = F.binary_cross_entropy_with_logits(pred_mask, target_mask)

    visible = target_mask > 0.5
    if visible.any():
        uv_loss = F.l1_loss(pred_uv[visible.expand_as(pred_uv)], target_uv[visible.expand_as(target_uv)])
    else:
        uv_loss = torch.tensor(0.0, device=pred.device)

    total = mask_weight * mask_loss + uv_weight * uv_loss

    return total, {
        "mask_loss": mask_loss.item(),
        "uv_loss": uv_loss.item(),
        "total_loss": total.item(),
    }
