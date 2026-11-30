"""
FedMed - synthetic BraTS-format cases for smoke tests (NOT for reporting results).

Each case has the real BraTS 2023 layout and label scheme:
  <case>/<case>-{t1c,t1n,t2f,t2w}.nii.gz, <case>-seg.nii.gz
  labels: 2 = edema shell, 1 = necrotic core, 3 = enhancing rim around the core
Tumour position and size are random per case; each modality gets a different
contrast for each label, plus noise and a brain-shaped ellipsoid.

    python -m backend.privacy.generate_synthetic_brats --cases 12 --size 48 --out datasets/synthetic_brats
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

MODALITIES = ["t1c", "t1n", "t2f", "t2w"]
# mean intensity per label (bg-brain, NETC, SNFH, ET) for each modality
CONTRAST = {"t1c": (100, 60, 95, 190), "t1n": (100, 70, 85, 95),
            "t2f": (100, 120, 185, 150), "t2w": (100, 170, 160, 140)}


def make_case(rng, size):
    shape = (size, size, max(16, int(size * 0.65)))   # BraTS volumes are 240x240x155
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    c = np.array(shape) / 2
    brain = ((zz - c[0]) / (0.45 * shape[0])) ** 2 + ((yy - c[1]) / (0.40 * shape[1])) ** 2 + ((xx - c[2]) / (0.45 * shape[2])) ** 2 <= 1

    center = c + rng.uniform(-0.15, 0.15, 3) * np.array(shape)
    r = rng.uniform(0.10, 0.18) * min(shape)
    d = np.sqrt((zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2)
    label = np.zeros(shape, np.uint8)
    label[(d <= 1.8 * r) & brain] = 2       # edema
    label[d <= r] = 3                       # enhancing rim
    label[d <= 0.6 * r] = 1                 # necrotic core

    images = {}
    for m in MODALITIES:
        img = np.zeros(shape, np.float32)
        for lab, mean in enumerate(CONTRAST[m]):
            img[(label == lab) & brain] = mean
        img[label > 0] = np.array(CONTRAST[m])[label[label > 0]]
        img += rng.normal(0, 12, shape).astype(np.float32) * brain
        img[~brain] = 0
        images[m] = img
    return images, label


def main(out: Path, cases: int, size: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(1, cases + 1):
        pid = f"BraTS-GLI-{i:05d}-000"
        d = out / pid
        d.mkdir(exist_ok=True)
        images, label = make_case(rng, size)
        affine = np.eye(4)
        nib.save(nib.Nifti1Image(label, affine), str(d / f"{pid}-seg.nii.gz"))
        for m, img in images.items():
            nib.save(nib.Nifti1Image(img, affine), str(d / f"{pid}-{m}.nii.gz"))
    print(f"Wrote {cases} synthetic cases of shape {label.shape} to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "datasets" / "synthetic_brats")
    ap.add_argument("--cases", type=int, default=12)
    ap.add_argument("--size", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.out, a.cases, a.size, a.seed)
