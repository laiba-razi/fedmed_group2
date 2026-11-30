"""
FedMed - evaluation (BraTS protocol).

* Predictions come from sliding-window inference over the WHOLE volume
  (ROI = training patch size), not from a random crop.
* Dice is reported per BraTS region and the headline "global Dice" is their mean:
      WT (whole tumour) = labels {1, 2, 3}
      TC (tumour core)  = labels {1, 3}
      ET (enhancing)    = label  {3}
  Background is never part of the score (including it would inflate Dice to ~0.99).
* Cases where a region is absent in both prediction and ground truth count as Dice 1
  (BraTS convention); absent in ground truth but predicted counts as 0.
"""

from typing import Dict

import torch
from monai.inferers import sliding_window_inference

from backend.federated.config import IMAGE_SIZE, REGIONS, SW_OVERLAP


def labels_to_regions(label: torch.Tensor) -> torch.Tensor:
    """(B, 1, H, W, D) or (B, H, W, D) integer labels -> (B, 3, H, W, D) boolean WT/TC/ET masks."""
    if label.dim() == 5:
        label = label[:, 0]
    label = label.long()
    wt = label > 0
    tc = (label == 1) | (label == 3)
    et = label == 3
    return torch.stack([wt, tc, et], dim=1)


def region_dice(pred_label: torch.Tensor, true_label: torch.Tensor) -> torch.Tensor:
    """Per-case, per-region Dice: returns (B, 3)."""
    p = labels_to_regions(pred_label).float()
    t = labels_to_regions(true_label).float()
    dims = (2, 3, 4)
    inter = (p * t).sum(dims)
    denom = p.sum(dims) + t.sum(dims)
    dice = (2 * inter) / denom.clamp(min=1e-8)
    return torch.where(denom == 0, torch.ones_like(dice), dice)


def predict_volume(model: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Full-volume logits via sliding-window inference (Gaussian-weighted overlap)."""
    return sliding_window_inference(
        image, roi_size=IMAGE_SIZE, sw_batch_size=1, predictor=model,
        overlap=SW_OVERLAP, mode="gaussian",
    )


@torch.no_grad()
def evaluate_model(model, loader, device, loss_fn=None) -> Dict[str, float]:
    """Return {"val_loss", "dice_wt", "dice_tc", "dice_et", "dice_mean", "num_cases"}."""
    model.eval()
    total = torch.zeros(len(REGIONS), dtype=torch.float64)
    cases, loss_sum, loss_batches = 0, 0.0, 0
    for batch in loader:
        if isinstance(batch, list):
            batch = batch[0]
        image = batch["image"].to(device)
        label = batch["label"].to(device)
        logits = predict_volume(model, image)
        if loss_fn is not None:
            loss_sum += float(loss_fn(logits, label))
            loss_batches += 1
        pred = logits.argmax(dim=1, keepdim=True)
        d = region_dice(pred, label).cpu().double()
        total += d.sum(0)
        cases += d.shape[0]
    per_region = (total / max(cases, 1)).tolist()
    out = {f"dice_{r.lower()}": float(v) for r, v in zip(REGIONS, per_region)}
    out["dice_mean"] = float(sum(per_region) / len(per_region)) if cases else 0.0
    out["val_loss"] = loss_sum / loss_batches if loss_batches else 0.0
    out["num_cases"] = cases
    return out
