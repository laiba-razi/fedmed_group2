"""
FedMed - BraTS 2023 data loading and hospital partitioning.

Each case folder holds <case>-{t1c,t1n,t2f,t2w}.nii(.gz) and <case>-seg.nii(.gz).
The 4 modalities are stacked as input channels; labels are 0/1/2/3
(BraTS 2021-style label 4 is mapped to 3 automatically).

Splits are deterministic (seed 42) and identical for federated and centralized runs:
  all cases -> (optional MAX_CASES subset) -> disjoint hospital partitions
  -> 80/20 train/val inside each hospital.
The centralized baseline trains on the union of the hospitals' train splits and is
validated on the union of their val splits, so the comparison is like-for-like.
"""

from pathlib import Path
from typing import List, Tuple

import torch
from monai.data import CacheDataset
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapLabelValued,
    NormalizeIntensityd,
    RandCropByPosNegLabeld,
    RandFlipd,
    SpatialPadd,
)
from torch.utils.data import DataLoader

from backend.federated.config import (
    BATCH_SIZE,
    CACHE_RATE,
    DATASET_ROOT,
    IMAGE_SIZE,
    MAX_CASES,
    MODALITIES,
    NUM_CLIENTS,
    NUM_WORKERS,
    RANDOM_SEED,
)


# ============================================================
# Discovery
# ============================================================

def find_file(folder: Path, filename: str):
    for ext in (".nii.gz", ".nii"):
        path = folder / f"{filename}{ext}"
        if path.exists():
            return str(path)
    return None


def get_patient_files(root: Path = None, max_cases: int = None) -> List[dict]:
    """List complete cases as MONAI dicts {"image": [4 paths], "label": path, "case_id": str}."""
    root = Path(root or DATASET_ROOT)
    max_cases = MAX_CASES if max_cases is None else max_cases
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {root}. Set FEDMED_DATASET_ROOT to the extracted BraTS 2023 folder."
        )
    patients = []
    for patient_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        pid = patient_dir.name
        images = [find_file(patient_dir, f"{pid}-{m}") for m in MODALITIES]
        label = find_file(patient_dir, f"{pid}-seg")
        if all(images) and label:
            patients.append({"image": images, "label": label, "case_id": pid})

    if max_cases and max_cases < len(patients):
        g = torch.Generator().manual_seed(RANDOM_SEED)
        keep = sorted(torch.randperm(len(patients), generator=g)[:max_cases].tolist())
        patients = [patients[i] for i in keep]
    return patients


# ============================================================
# Transforms
# ============================================================

def _load():
    return [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        MapLabelValued(keys="label", orig_labels=[4], target_labels=[3]),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),  # z-score on brain voxels
    ]


def get_train_transforms():
    return Compose(_load() + [
        SpatialPadd(keys=["image", "label"], spatial_size=IMAGE_SIZE),
        RandCropByPosNegLabeld(
            keys=["image", "label"], label_key="label", spatial_size=IMAGE_SIZE,
            pos=1, neg=1, num_samples=1, image_key="image", image_threshold=0,
        ),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        EnsureTyped(keys=["image", "label"], track_meta=False),
    ])


def get_val_transforms():
    """Whole volume, no cropping: evaluated with sliding-window inference."""
    return Compose(_load() + [EnsureTyped(keys=["image", "label"], track_meta=False)])


# ============================================================
# Partitioning
# ============================================================

def partition_dataset(data: list, client_id: int, num_clients: int = 3, seed: int = RANDOM_SEED) -> list:
    """Deterministic, disjoint, complete partition of the cases across hospitals."""
    if client_id < 0 or client_id >= num_clients:
        raise ValueError(f"Invalid client_id {client_id} for num_clients={num_clients}")
    generator = torch.Generator().manual_seed(seed)
    shuffled = torch.randperm(len(data), generator=generator).tolist()
    chunk, remainder = divmod(len(data), num_clients)
    start = client_id * chunk + min(client_id, remainder)
    end = start + chunk + (1 if client_id < remainder else 0)
    return [data[i] for i in shuffled[start:end]]


def split_client(client_id: int, num_clients: int = NUM_CLIENTS, seed: int = RANDOM_SEED,
                 patients: list = None) -> Tuple[list, list]:
    """(train_cases, val_cases) for one hospital: 80/20 split of its partition."""
    patients = get_patient_files() if patients is None else patients
    cases = partition_dataset(patients, client_id, num_clients, seed=seed)
    n_train = max(1, int(0.8 * len(cases))) if len(cases) > 1 else len(cases)
    g = torch.Generator().manual_seed(seed + client_id)
    order = torch.randperm(len(cases), generator=g).tolist()
    return [cases[i] for i in order[:n_train]], [cases[i] for i in order[n_train:]]


def _loaders(train_data, val_data, batch_size, num_workers):
    train_ds = CacheDataset(data=train_data, transform=get_train_transforms(),
                            cache_rate=CACHE_RATE, num_workers=num_workers)
    val_ds = CacheDataset(data=val_data, transform=get_val_transforms(),
                          cache_rate=CACHE_RATE, num_workers=num_workers)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def get_client_dataloader(client_id: int, num_clients: int = NUM_CLIENTS, batch_size: int = BATCH_SIZE,
                          num_workers: int = NUM_WORKERS, seed: int = RANDOM_SEED):
    train_data, val_data = split_client(client_id, num_clients, seed)
    print(f"Hospital {client_id + 1}/{num_clients}: {len(train_data)} train / {len(val_data)} val cases")
    return _loaders(train_data, val_data, batch_size, num_workers)


def get_centralized_dataloaders(num_clients: int = NUM_CLIENTS, batch_size: int = BATCH_SIZE,
                                num_workers: int = NUM_WORKERS, seed: int = RANDOM_SEED):
    """Pooled baseline: union of every hospital's train split / val split."""
    patients = get_patient_files()
    train_data, val_data = [], []
    for cid in range(num_clients):
        tr, va = split_client(cid, num_clients, seed, patients=patients)
        train_data += tr
        val_data += va
    print(f"Centralized: {len(train_data)} train / {len(val_data)} val cases")
    return _loaders(train_data, val_data, batch_size, num_workers)


def get_val_cases(num_clients: int = NUM_CLIENTS, seed: int = RANDOM_SEED) -> list:
    patients = get_patient_files()
    return [c for cid in range(num_clients) for c in split_client(cid, num_clients, seed, patients=patients)[1]]
