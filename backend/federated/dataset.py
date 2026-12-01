"""
FedMed - BraTS data loading, held-out test split and hospital partitioning.

Both BraTS layouts are read (the 1,251 BraTS 2021 training cases are the same
patients as the BraTS 2023 adult-glioma training set, renamed):
  BraTS 2023: <case>/<case>-{t1c,t1n,t2f,t2w,seg}.nii.gz      labels 0/1/2/3
  BraTS 2021: <case>/<case>_{t1ce,t1,flair,t2,seg}.nii.gz     labels 0/1/2/4
Input channels are always ordered T1-contrast, T1-native, T2-FLAIR, T2; label 4 -> 3.

Splits are deterministic (seed 42) and identical for federated and centralized runs:
  all cases -> (optional MAX_CASES subset)
            -> TEST split (held out: never trained on, never used for model selection)
            -> remaining cases partitioned across hospitals
            -> 80/20 train/val inside each hospital (val = model selection).
The centralized baseline trains on the union of the hospitals' train splits and
selects on the union of their val splits; every model is finally scored on TEST.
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
    PUBLIC_CASES,
    PUBLIC_DATASET_ROOT,
    RANDOM_SEED,
    TEST_FRACTION,
)


# ============================================================
# Discovery
# ============================================================

# file-name suffix for each input channel / the label, per BraTS release
NAMING = {
    "brats2023": {"t1c": "-t1c", "t1n": "-t1n", "t2f": "-t2f", "t2w": "-t2w", "seg": "-seg"},
    "brats2021": {"t1c": "_t1ce", "t1n": "_t1", "t2f": "_flair", "t2w": "_t2", "seg": "_seg"},
}


def find_file(folder: Path, filename: str):
    for ext in (".nii.gz", ".nii"):
        path = folder / f"{filename}{ext}"
        if path.exists():
            return str(path)
    return None


def _case_files(patient_dir: Path):
    pid = patient_dir.name
    for naming in NAMING.values():
        images = [find_file(patient_dir, f"{pid}{naming[m]}") for m in MODALITIES]
        label = find_file(patient_dir, f"{pid}{naming['seg']}")
        if all(images) and label:
            return images, label
    return None


def get_patient_files(root: Path = None, max_cases: int = None) -> List[dict]:
    """List complete cases as MONAI dicts {"image": [4 paths], "label": path, "case_id": str}."""
    root = Path(root or DATASET_ROOT)
    max_cases = MAX_CASES if max_cases is None else max_cases
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {root}. Set FEDMED_DATASET_ROOT to the folder holding the BraTS case folders."
        )
    patients = []
    for patient_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        found = _case_files(patient_dir)
        if found:
            patients.append({"image": found[0], "label": found[1], "case_id": patient_dir.name})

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


def split_test(patients: list, test_fraction: float = TEST_FRACTION, seed: int = RANDOM_SEED) -> Tuple[list, list]:
    """(pool for the hospitals, held-out test cases). The test cases belong to no hospital."""
    n_test = int(round(test_fraction * len(patients))) if test_fraction > 0 else 0
    if n_test and len(patients) - n_test < 2:
        n_test = 0
    g = torch.Generator().manual_seed(seed + 1000)
    order = torch.randperm(len(patients), generator=g).tolist()
    test = sorted(order[:n_test])
    pool = sorted(order[n_test:])
    return [patients[i] for i in pool], [patients[i] for i in test]


def get_test_cases(seed: int = RANDOM_SEED) -> list:
    return split_test(get_patient_files(), seed=seed)[1]


def get_test_dataloader(num_workers: int = NUM_WORKERS):
    cases = get_test_cases()
    ds = CacheDataset(data=cases, transform=get_val_transforms(), cache_rate=0.0, num_workers=1)
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=num_workers)


def split_client(client_id: int, num_clients: int = NUM_CLIENTS, seed: int = RANDOM_SEED,
                 patients: list = None) -> Tuple[list, list]:
    """(train_cases, val_cases) for one hospital: 80/20 split of its partition of the non-test pool."""
    patients = get_patient_files() if patients is None else patients
    pool, _ = split_test(patients, seed=seed)
    cases = partition_dataset(pool, client_id, num_clients, seed=seed)
    n_train = max(1, int(0.8 * len(cases))) if len(cases) > 1 else len(cases)
    g = torch.Generator().manual_seed(seed + client_id)
    order = torch.randperm(len(cases), generator=g).tolist()
    return [cases[i] for i in order[:n_train]], [cases[i] for i in order[n_train:]]


def _loaders(train_data, val_data, batch_size, num_workers):
    # Caching runs in ONE thread: multi-threaded caching occasionally collapsed the 4 stacked
    # modalities into 1 channel (race in image loading). DataLoader workers stay parallel.
    train_ds = CacheDataset(data=train_data, transform=get_train_transforms(),
                            cache_rate=CACHE_RATE, num_workers=1)
    val_ds = CacheDataset(data=val_data, transform=get_val_transforms(),
                          cache_rate=CACHE_RATE, num_workers=1)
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


def get_public_cases(max_cases: int = None) -> list:
    """Public pretraining cases (separate folder; disjoint from every hospital and the test set)."""
    max_cases = PUBLIC_CASES if max_cases is None else max_cases
    return get_patient_files(root=PUBLIC_DATASET_ROOT, max_cases=max_cases)


def get_public_dataloaders(batch_size: int = BATCH_SIZE, num_workers: int = NUM_WORKERS, seed: int = RANDOM_SEED):
    """85/15 train/val split of the public cases, for pretraining."""
    cases = get_public_cases()
    n_train = max(1, int(round(0.85 * len(cases))))
    g = torch.Generator().manual_seed(seed + 2000)
    order = torch.randperm(len(cases), generator=g).tolist()
    train_data, val_data = [cases[i] for i in order[:n_train]], [cases[i] for i in order[n_train:]]
    print(f"Public pretraining: {len(train_data)} train / {len(val_data)} val cases")
    return _loaders(train_data, val_data, batch_size, num_workers)
