"""
FedMed - MRI viewer data: real validation volumes + real model predictions.

For one held-out TEST case this module
  1. loads the 4 MRI modalities and the ground-truth segmentation,
  2. runs sliding-window inference with the centralized baseline checkpoint and
     the best federated global model (whichever exist),
  3. caches everything in logs/viewer_cache/<case>.npz (recomputed when a
     checkpoint is newer than the cache),
  4. renders any axial slice as a PNG with WT / TC / ET overlays.
"""

import base64
import io
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from backend.federated import config as C

OVERLAY_COLORS = {"WT": (6, 182, 212), "TC": (139, 92, 246), "ET": (16, 185, 129)}   # cyan / violet / emerald
MODALITY_INDEX = {m: i for i, m in enumerate(C.MODALITIES)}                        # t1c, t1n, t2f, t2w
MODELS = {"centralized": C.CENTRALIZED_MODEL_PATH, "federated": C.BEST_MODEL_PATH}
CACHE_DIR = C.METRICS_DIR / "viewer_cache"


class ViewerUnavailable(RuntimeError):
    pass


def _pick_case(case_id: Optional[str]) -> dict:
    """A held-out TEST case (never trained on or used for selection); val case if there is no test split."""
    from backend.federated.dataset import get_test_cases, get_val_cases
    try:
        cases = get_test_cases() or get_val_cases()
    except FileNotFoundError as e:
        raise ViewerUnavailable(str(e))
    if not cases:
        raise ViewerUnavailable("No held-out cases found in the dataset.")
    if case_id:
        match = [c for c in cases if c["case_id"] == case_id]
        if not match:
            raise ViewerUnavailable(f"{case_id} is not a held-out case.")
        return match[0]
    return cases[0]


def _region_masks(label: np.ndarray) -> Dict[str, np.ndarray]:
    return {"WT": label > 0, "TC": (label == 1) | (label == 3), "ET": label == 3}


def _dice(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    out = {}
    for r, p in _region_masks(pred).items():
        t = _region_masks(true)[r]
        denom = p.sum() + t.sum()
        out[r] = 1.0 if denom == 0 else float(2 * (p & t).sum() / denom)
    out["mean"] = float(np.mean([out[r] for r in C.REGIONS]))
    return out


def _build_cache(case: dict, cache_path: Path) -> None:
    import nibabel as nib
    import torch
    from backend.federated.dataset import get_val_transforms
    from backend.federated.metrics import predict_volume
    from backend.federated.model import create_model

    item = get_val_transforms()(dict(case))
    image = item["image"].float()                       # (4, H, W, D), z-scored
    label = item["label"][0].numpy().astype(np.uint8)   # (H, W, D)
    spacing = nib.load(case["label"]).header.get_zooms()[:3]

    arrays = {"image": image.numpy().astype(np.float16), "label": label,
              "voxel_ml": np.float32(np.prod(spacing) / 1000.0)}
    for name, ckpt in MODELS.items():
        if not ckpt.exists():
            continue
        model = create_model()
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.eval()
        with torch.no_grad():
            logits = predict_volume(model, image.unsqueeze(0))
        arrays[f"pred_{name}"] = logits.argmax(1)[0].numpy().astype(np.uint8)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **arrays)


def _load_cached_only(case_id: Optional[str]) -> dict:
    """No dataset on this machine (e.g. results downloaded from Kaggle): use a pre-rendered case."""
    cached = sorted(CACHE_DIR.glob("*.npz")) if CACHE_DIR.exists() else []
    if case_id:
        cached = [p for p in cached if p.stem == case_id]
    if not cached:
        raise ViewerUnavailable("No dataset found and no pre-rendered case in logs/viewer_cache/. "
                                "Set FEDMED_DATASET_ROOT, or unzip fedmed_results.zip from the Kaggle run.")
    data = dict(np.load(cached[0]))
    data["case_id"] = cached[0].stem
    return data


def load_case(case_id: Optional[str] = None) -> dict:
    if not C.DATASET_ROOT.exists():
        return _load_cached_only(case_id)
    case = _pick_case(case_id)
    cache_path = CACHE_DIR / f"{case['case_id']}.npz"
    newest_ckpt = max((p.stat().st_mtime for p in MODELS.values() if p.exists()), default=0)
    if not cache_path.exists() or cache_path.stat().st_mtime < newest_ckpt:
        _build_cache(case, cache_path)
    data = dict(np.load(cache_path))
    data["case_id"] = case["case_id"]
    return data


def _window(slice_2d: np.ndarray) -> np.ndarray:
    """Map z-scored intensities to 0-255 using the 1st-99th percentile of brain voxels."""
    brain = slice_2d[slice_2d != 0]
    if brain.size < 10:
        return np.zeros(slice_2d.shape, np.uint8)
    lo, hi = np.percentile(brain, [1, 99])
    return (np.clip((slice_2d - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def render_slice(image: np.ndarray, seg: Optional[np.ndarray], z: int, modality: str,
                 show: Dict[str, bool], alpha: float = 0.45) -> str:
    from PIL import Image

    gray = _window(image[MODALITY_INDEX[modality], :, :, z].astype(np.float32))
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    if seg is not None:
        for region, mask in _region_masks(seg[:, :, z]).items():   # WT, then TC, then ET on top
            if show.get(region, True) and mask.any():
                rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.array(OVERLAY_COLORS[region], np.float32)
    rgb = np.rot90(rgb.astype(np.uint8))                           # radiological display orientation
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def slice_payload(slice_idx: int, modality: str, show: Dict[str, bool], case_id: Optional[str] = None) -> dict:
    data = load_case(case_id)
    image, label = data["image"], data["label"]
    depth = image.shape[-1]
    z = int(np.clip(slice_idx - 1, 0, depth - 1))       # slider is 1-based
    modality = modality.lower()
    if modality not in MODALITY_INDEX:
        raise ViewerUnavailable(f"Unknown modality {modality}; use one of {C.MODALITIES}.")
    voxel_ml = float(data["voxel_ml"])

    panels = {"ground_truth": {"image": render_slice(image, label, z, modality, show),
                               "tumor_volume_ml": round(float((label > 0).sum()) * voxel_ml, 2)}}
    for name in MODELS:
        pred = data.get(f"pred_{name}")
        if pred is None:
            panels[name] = None
            continue
        panels[name] = {"image": render_slice(image, pred, z, modality, show),
                        "dice": _dice(pred, label),
                        "tumor_volume_ml": round(float((pred > 0).sum()) * voxel_ml, 2)}
    return {
        "case_id": data["case_id"],
        "dimensions": list(image.shape[1:]),
        "num_slices": depth,
        "slice_idx": z + 1,
        "modality": modality,
        "slice_has_tumor": bool((label[:, :, z] > 0).any()),
        "panels": panels,
    }
