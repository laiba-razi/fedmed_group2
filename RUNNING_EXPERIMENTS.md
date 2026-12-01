# Running the FedMed experiments on a GPU (Kaggle / Colab)

Everything below produces the numbers for the README results table. The ready-made notebook
[`kaggle/fedmed_kaggle.ipynb`](kaggle/fedmed_kaggle.ipynb) runs all of these steps: upload it to Kaggle, edit its Settings cell, and run. Each command writes a
JSON log you can quote: the federated runs to `logs/<name>.json`, the baseline to
`logs/centralized_metrics.json`.

## 1. Environment

- GPU: one T4 (16 GB) or P100 is enough. All 3 hospital processes share it.
- Python 3.10–3.13 (TenSEAL 0.3.18 has wheels up to 3.13; Kaggle currently runs 3.13).

```bash
git clone <your fork of fedmed_group2> && cd fedmed_group2
pip install -r requirements.txt
bash backend/privacy/generate_certs.sh 3
```

## 2. Data

Either release works. The 1,251 BraTS 2021 training cases are the same patients as the BraTS 2023
adult-glioma (GLI) training set, renamed:
- BraTS 2023: `<case>/<case>-{t1c,t1n,t2f,t2w,seg}.nii.gz`, labels 0/1/2/3
- BraTS 2021: `<case>/<case>_{t1ce,t1,flair,t2,seg}.nii.gz`, labels 0/1/2/4 (4 is mapped to 3)

On Kaggle, the notebook unpacks the "BRaTS 2021 Task 1" dataset (3 tar files) for you.
Elsewhere, point FedMed at the folder that contains the case folders:

```bash
export FEDMED_DATASET_ROOT=/kaggle/input/<brats-2023-gli>/<folder with BraTS-GLI-xxxxx-xxx dirs>
python -c "from backend.federated.dataset import get_patient_files as g; print(len(g()), 'cases')"
```

## 3. Budget for a 12-hour session

A full pass over 1,251 volumes is slow, mostly because of NIfTI decompression. Options:

```bash
export FEDMED_MAX_CASES=300     # seeded subset: 100 cases per hospital, 80/20 train/val
export FEDMED_WORKERS=0         # keep 0 on Kaggle: forked DataLoader workers aborted there (CUDA + fork)
export FEDMED_CACHE_RATE=0.3    # cache decoded volumes in RAM (raise if memory allows)
```

If you hit GPU out-of-memory with three hospitals on one GPU, use `export FEDMED_PATCH=96,96,96`.
Whatever you choose, **state it when you report the result** (e.g. "300-case subset, 96³ patches").

## 4. Runs (same budget for all four)

15% of the cases are held out as a TEST set before the hospitals get their data. Models are selected
on validation (best epoch / round) and scored once on TEST at the end.

Use rounds × local epochs = centralized epochs, so the comparison is fair.

```bash
python -m backend.federated.centralized --epochs 20
python launch_federated.py --rounds 20 --name fl_plain
python launch_federated.py --rounds 20 --he --name fl_he
python launch_federated.py --rounds 20 --he --dp --epsilon 3.2 --name fl_he_dp
python -m backend.federated.evaluate_test --runs fl_plain fl_he fl_he_dp   # -> logs/test_results.json
cp logs/fl_he.json logs/fl_metrics.json      # the dashboard reads logs/fl_metrics.json
cp checkpoints/fl_he/best_model.pth checkpoints/best_model.pth   # the viewer reads this
```
Each named run keeps its checkpoints in `checkpoints/<name>/`.

The launcher generates the CKKS keys (`backend/privacy/.keys/`, git-ignored) and checks the certificates.
Training stops early if you interrupt it; the round log is written after every round, so partial
runs are still readable.

## 5. Read the results

```bash
python - <<'EOF'
import json
c = json.load(open("logs/centralized_metrics.json"))
print("centralized", round(c["best_dice_score"], 4))
for n in ["fl_plain", "fl_he", "fl_he_dp"]:
    d = json.load(open(f"logs/{n}.json"))
    best = max(d["rounds"], key=lambda r: r.get("dice_score", 0))
    print(n, "best round", best["round"], "Dice", round(best["dice_score"], 4),
          "WT/TC/ET", [round(best[k], 3) for k in ("dice_wt", "dice_tc", "dice_et")],
          "eps", best.get("dp_epsilon"), "cipher MB/hospital", best.get("he_ciphertext_mb_per_client"))
EOF
```

What to expect:
- **fl_he ≈ fl_plain.** CKKS adds noise of about 1e-7 to the averaged weights, so accuracy is unchanged. Only time and bandwidth go up (~15–20× larger updates).
- **fl_plain a little below centralized.** The gap is the cost of federated training on these splits.
- **fl_he_dp lower.** That's the privacy–utility trade-off. With ~80 train cases per hospital the DP noise is large; more cases per hospital or a larger ε narrows the gap.

## 6. What each number means (for the write-up)

- **Global Dice**: mean of the WT, TC and ET Dice, computed on whole validation volumes with sliding-window inference and averaged over hospitals, weighted by validation cases. Background is excluded.
- **dp_epsilon**: privacy spent by the worst-case hospital after that round. The RDP accountant uses δ = 1e-5. DP-SGD uses fixed-size batches (Poisson sampling off, because 3D volumes can't form the empty batches Poisson sampling produces), which is the standard practical approximation.
- **he_ciphertext_mb / he_expansion / he_seconds**: per-hospital encrypted update size, its ratio to the plaintext float32 size, and encryption time.

## 7. Viewer

After training, `python -m backend.api` plus the frontend show a held-out validation case. Each
slice has three panels: the ground truth, the centralized model's prediction, and the federated
model's prediction, each with its own Dice.
