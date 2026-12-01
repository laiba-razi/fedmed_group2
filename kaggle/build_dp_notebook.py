"""Builds kaggle/fedmed_dp_finetune.ipynb: public pretraining + federated (DP) fine-tuning.

Reuses the main notebook's proven cells (clone, install, unit tests, process-safe run
helpers) by section title, so fixes there flow into both notebooks. Build the main
notebook first:  python kaggle/build_main_notebook.py && python kaggle/build_dp_notebook.py
"""
import json
import sys

import nbformat as nbf

MAIN = "kaggle/fedmed_kaggle.ipynb"
OUT = sys.argv[1] if len(sys.argv) > 1 else "kaggle/fedmed_dp_finetune.ipynb"
RUN1_TEST_FINGERPRINT = "86244fb100b2"   # sha1 of run 1's sorted test case ids (36 cases)

main = json.load(open(MAIN))


def shared(title_prefix: str) -> str:
    """Source of the code cell that follows the main notebook's markdown cell starting with title_prefix."""
    cells = main["cells"]
    for i, c in enumerate(cells):
        if c["cell_type"] == "markdown" and "".join(c["source"]).startswith(title_prefix):
            return "".join(cells[i + 1]["source"])
    raise KeyError(title_prefix)


cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r'''
# FedMed on Kaggle, part 2: public pretraining + federated DP fine-tuning

**Why this notebook exists.** In run 1, DP-SGD at ε = 3.2 trained *from scratch* reached a test Dice of only 0.013.
With 54 patients per hospital and one 3D scan per step, the DP noise per update (σ/B ≈ 1.06) matched the clipped
gradient on every one of 4.8 M parameters. The standard fix in DP deep learning is to **pretrain on public data, then
fine-tune privately**. BraTS is public, so cases that belong to no hospital (and aren't test cases) pretrain the
model. The hospitals then fine-tune it federatedly, with **DP-SGD on only the final output block** (3,897 parameters),
where the noise is ~35× smaller relative to the signal.

**Runs (all scored on the same 36 held-out test cases as run 1, checked by fingerprint):**
| run | what it is |
|---|---|
| `public_pretrained` | trained only on public cases: no hospital data at all |
| `ft_all_he` | federated fine-tuning of the whole model, CKKS on, no DP |
| `ft_head_he` | federated fine-tuning of the output block only, CKKS on, no DP |
| `ft_head_he_dp` | same, **with DP-SGD (ε = 3.2, δ = 1e-5)**: the fixed DP run |

Comparing `ft_head_he_dp` with `ft_head_he` isolates the cost of DP. Comparing it with `public_pretrained` shows
what the hospitals' private data adds under DP.

### How to run
1. Push the branch (already done if `fedmed-real-privacy` on GitHub has `kaggle/fedmed_dp_finetune.ipynb`).
2. Kaggle → **Create → New Notebook → File → Import Notebook** → upload `kaggle/fedmed_dp_finetune.ipynb`.
3. Session options: **GPU T4 ×2**, **Internet On**. **Add Input** → "BRaTS 2021 Task 1 Dataset" (dschettler8845).
4. **Run All** and watch cells 1–7 (setup, extraction, unit tests, a 1-round DP smoke test with a time estimate).
   If those pass, stop the session and use **Save Version → Save & Run All (Commit)** for the full run (~3 h).
5. Download **`fedmed_dp_results.zip`** from the Output tab and unzip it in the repo root.
''')

md("## Settings")
code(r'''
REPO = "https://github.com/laiba-razi/fedmed_group2.git"   # team repo (public); branch below holds this work
BRANCH = "fedmed-real-privacy"
PRIVATE_REPO = False

KAGGLE_DATASET_DIR = "/kaggle/input/datasets/dschettler8845/brats-2021-task1"
DATA_DIR = "/tmp/brats2021"            # private (hospital + test) cases: the SAME cases as run 1
PUBLIC_DIR = "/tmp/brats2021_public"   # public pretraining cases: disjoint from DATA_DIR
WORK_DIR = "/kaggle/working/fedmed"
OUTPUT_DIR = "/kaggle/working"

MAX_CASES = 240          # must stay 240: reproduces run 1's hospitals and its 36 test cases
PUBLIC_CASES = 200       # public pretraining pool (85% train / 15% val)
PRETRAIN_EPOCHS = 15
FT_ROUNDS = 10           # federated fine-tuning rounds
LOCAL_EPOCHS = 1
EPSILON = 3.2            # DP target over the whole fine-tuning run (delta = 1e-5)
FULL_LR = 1e-4           # learning rate when fine-tuning the whole model
HEAD_LR = 1e-3           # learning rate when fine-tuning only the output block (with and without DP)
PATCH = "128,128,128"

RUN_SMOKE_TEST = True
RUN_PRETRAIN = True
RUN_FT_ALL = True
RUN_FT_HEAD = True
RUN_FT_HEAD_DP = True
RUN_TEST_EVAL = True

EXTRA_ENV = {}
''')

md("## 1. Get the code")
code(shared("## 1. Get the code"))

md("## 2. Install dependencies, make certificates, check the GPU")
code(shared("## 2. Install"))

md(r'''
## 3. Unpack BraTS 2021 into two disjoint pools
One streaming pass over the archives. Each case goes by a hash of its id:
- **private** (`DATA_DIR`): exactly run 1's rule, so the hospitals and the 36 test cases are identical;
- **public** (`PUBLIC_DIR`): the next hash band, so no public case can be a hospital or test case.
''')
code(r'''
import glob, hashlib, re, shutil, tarfile
from pathlib import Path

def find_dataset_dir():
    if os.path.isdir(KAGGLE_DATASET_DIR) and glob.glob(os.path.join(KAGGLE_DATASET_DIR, "*.tar")):
        return KAGGLE_DATASET_DIR
    hits = glob.glob("/kaggle/input/**/BraTS2021_Training_Data.tar", recursive=True)
    assert hits, "BraTS2021_Training_Data.tar not found: Add Input -> 'BRaTS 2021 Task 1 Dataset' (dschettler8845)"
    return os.path.dirname(hits[0])

FILE_RE = re.compile(r"(BraTS2021_\d{5})_(flair|t1|t1ce|t2|seg)\.nii(\.gz)?$")
TOTAL_CASES = 1251
PRIVATE_FRAC = min(1.0, 1.2 * MAX_CASES / TOTAL_CASES)                    # identical to run 1
PUBLIC_FRAC = min(1.0 - PRIVATE_FRAC, 1.2 * PUBLIC_CASES / TOTAL_CASES)

def pool_of(case_id):
    h = int(hashlib.md5(case_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < PRIVATE_FRAC:
        return Path(DATA_DIR)
    if h < PRIVATE_FRAC + PUBLIC_FRAC:
        return Path(PUBLIC_DIR)
    return None

def extract(dataset_dir):
    marker = Path(PUBLIC_DIR) / f".extracted_{MAX_CASES}_{PUBLIC_CASES}"
    if marker.exists():
        print("already extracted"); return
    tars = sorted(glob.glob(os.path.join(dataset_dir, "*.tar")), key=lambda p: "Training_Data" not in p)
    need_gb = sum(os.path.getsize(t) for t in tars) / 1e9 * (PRIVATE_FRAC + PUBLIC_FRAC) * 1.05
    for d in (DATA_DIR, PUBLIC_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(DATA_DIR).free / 1e9
    print(f"need ~{need_gb:.1f} GB | free {free_gb:.0f} GB")
    assert free_gb > need_gb, "Not enough scratch disk"
    t0, n = time.time(), 0
    for tar_path in tars:
        print(f"streaming {os.path.basename(tar_path)} ...")
        with tarfile.open(tar_path, mode="r|*") as tf:
            for m in tf:
                match = FILE_RE.search(os.path.basename(m.name)) if m.isfile() else None
                pool = pool_of(match.group(1)) if match else None
                if pool is None:
                    continue
                dst = pool / match.group(1) / os.path.basename(m.name)
                dst.parent.mkdir(exist_ok=True)
                with tf.extractfile(m) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
                n += 1
    complete = lambda d: {p.name for p in Path(d).iterdir() if p.is_dir() and len(list(p.glob("*.nii*"))) == 5}
    priv, pub = complete(DATA_DIR), complete(PUBLIC_DIR)
    assert not priv & pub, "public and private pools overlap"
    print(f"extracted {n} files in {time.time()-t0:.0f}s -> {len(priv)} private + {len(pub)} public complete cases (disjoint)")
    marker.touch()

extract(find_dataset_dir())
''')

md("## 4. Configure, and check the test set is exactly run 1's")
code(r'''
os.environ.update({
    "FEDMED_DATASET_ROOT": DATA_DIR,
    "FEDMED_MAX_CASES": str(MAX_CASES),
    "FEDMED_PUBLIC_ROOT": PUBLIC_DIR,
    "FEDMED_PUBLIC_CASES": str(PUBLIC_CASES),
    "FEDMED_PATCH": PATCH,
    "FEDMED_WORKERS": "0",
    "FEDMED_CACHE_RATE": "0.2",
    "FEDMED_TEST_FRACTION": "0.15",
    **EXTRA_ENV,
})
check = r"""
import hashlib
from backend.federated.dataset import get_patient_files, split_test, split_client, get_public_cases
p = get_patient_files(); pool, test = split_test(p); pub = get_public_cases()
fp = hashlib.sha1(",".join(sorted(c["case_id"] for c in test)).encode()).hexdigest()[:12]
print(f"private: {len(p)} cases -> {len(test)} TEST (fingerprint {fp}), {len(pool)} for hospitals")
for k in range(3):
    tr, va = split_client(k, 3, patients=p); print(f"  hospital {k+1}: {len(tr)} train / {len(va)} val")
print(f"public: {len(pub)} cases | overlap with private: {len({c['case_id'] for c in pub} & {c['case_id'] for c in p})}")
print("FINGERPRINT", fp)
"""
r = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True)
print(r.stdout); assert r.returncode == 0, r.stderr[-2000:]
RUN1_TEST_FINGERPRINT = "__FINGERPRINT__"
assert f"FINGERPRINT {RUN1_TEST_FINGERPRINT}" in r.stdout, "Test set differs from run 1: results would not be comparable (keep MAX_CASES = 240)"
print("test set identical to run 1 ✓")
'''.replace("__FINGERPRINT__", RUN1_TEST_FINGERPRINT))

md("## 5. Unit tests (incl. public/private separation, head-only training, DP on the head)")
code(shared("## 5. Unit tests"))

md("## 6. Helpers")
code(shared("## 6. Helpers").replace('"fedmed_results"', '"fedmed_dp_results"').replace("fedmed_results.zip", "fedmed_dp_results.zip"))

md("## 7. Smoke test: 1 round of DP head fine-tuning with CKKS (random start), plus a time estimate")
code(r'''
if RUN_SMOKE_TEST:
    run(FL + ["--rounds", "1", "--he", "--dp", "--epsilon", str(EPSILON), "--trainable", "head",
              "--lr", str(HEAD_LR), "--name", "smoke_dp"], "smoke_dp")
    s = json.load(open("logs/smoke_dp.json"))
    per_round = s["elapsed_seconds"] / max(1, s["num_rounds_completed"])
    n_pub, n_priv = PUBLIC_CASES * 0.85, 54
    est = {"public pretraining": (PRETRAIN_EPOCHS * per_round * n_pub / n_priv * 1.2) if RUN_PRETRAIN else 0,
           "ft_all_he": FT_ROUNDS * per_round * 1.1 if RUN_FT_ALL else 0,
           "ft_head_he": FT_ROUNDS * per_round * 0.9 if RUN_FT_HEAD else 0,
           "ft_head_he_dp": FT_ROUNDS * per_round if RUN_FT_HEAD_DP else 0}
    for k, v in est.items():
        print(f"  {k:20s} ~{v/60:5.0f} min")
    total = sum(est.values()) / 3600 + (time.time() - T_START) / 3600
    print(f"Estimated total: {total:.1f} h of 12 h" + ("  -> lower PRETRAIN_EPOCHS or FT_ROUNDS!" if total > 11 else "  -> OK"))
    last = [r for r in s["rounds"] if r.get("clients")][-1]
    print("trainable params per hospital:", {c["name"]: c.get("trainable_params") for c in last["clients"]},
          "| eps after 1 round:", last.get("dp_epsilon"))
    shutil.rmtree("checkpoints/smoke_dp", ignore_errors=True)
''')

md("## 8. Public pretraining (no hospital data)")
code(r'''
if RUN_PRETRAIN:
    run([sys.executable, "-m", "backend.federated.centralized", "--data", "public", "--epochs", str(PRETRAIN_EPOCHS)],
        "public_pretrain")
    save_results()
INIT = ["--init-checkpoint", "checkpoints/public_pretrained.pth"]
''')

md("## 9. Federated fine-tuning of the whole model (CKKS, no DP)")
code(r'''
if RUN_FT_ALL:
    run(FL + ["--rounds", str(FT_ROUNDS), "--he", *INIT, "--trainable", "all", "--lr", str(FULL_LR), "--name", "ft_all_he"], "ft_all_he")
    save_results()
''')

md("## 10. Federated fine-tuning of the output block only (CKKS, no DP): the DP run's control")
code(r'''
if RUN_FT_HEAD:
    run(FL + ["--rounds", str(FT_ROUNDS), "--he", *INIT, "--trainable", "head", "--lr", str(HEAD_LR), "--name", "ft_head_he"], "ft_head_he")
    save_results()
''')

md("## 11. Federated DP fine-tuning of the output block (CKKS + DP-SGD, ε = 3.2): the fixed DP run")
code(r'''
if RUN_FT_HEAD_DP:
    run(FL + ["--rounds", str(FT_ROUNDS), "--he", "--dp", "--epsilon", str(EPSILON), *INIT, "--trainable", "head",
              "--lr", str(HEAD_LR), "--name", "ft_head_he_dp"], "ft_head_he_dp")
    save_results()
''')

md("## 12. Score every model once on the held-out TEST cases")
code(r'''
if RUN_TEST_EVAL:
    runs = ["public_pretrained"] + [n for n, on in [("ft_all_he", RUN_FT_ALL), ("ft_head_he", RUN_FT_HEAD),
                                                    ("ft_head_he_dp", RUN_FT_HEAD_DP)] if on]
    run([sys.executable, "-m", "backend.federated.evaluate_test", "--no-centralized", "--runs", *runs,
         "--out", "test_results_dp.json"], "test_eval_dp")
    save_results()
''')

md("## 13. Results (run 1's numbers on the same 36 test cases included for comparison)")
code(r'''
import pandas as pd
RUN1 = {"centralized (run 1)": 0.7433, "fl_plain (run 1)": 0.6452, "fl_he (run 1)": 0.6571, "fl_he_dp from scratch (run 1)": 0.0132}
test = json.load(open("logs/test_results_dp.json"))["models"] if os.path.exists("logs/test_results_dp.json") else {}
rows = []
for name, t in test.items():
    log = f"logs/{name}.json"
    eps = trainable = None
    if os.path.exists(log):
        d = json.load(open(log)); r = [x for x in d["rounds"] if "dice_score" in x]
        b = max(r, key=lambda x: x["dice_score"]) if r else {}
        eps = b.get("dp_epsilon")
        trainable = (b.get("clients") or [{}])[0].get("trainable_params")
    rows.append({"setting": name, "TEST_dice": t["dice_mean"], "WT": t["dice_wt"], "TC": t["dice_tc"], "ET": t["dice_et"],
                 "trainable_params": trainable, "eps_selected_model": eps})
for k, v in RUN1.items():
    rows.append({"setting": k, "TEST_dice": v})
df = pd.DataFrame(rows)
setup = (f"Same 36 held-out test cases as run 1. Public pretraining: {PUBLIC_CASES} public cases, {PRETRAIN_EPOCHS} epochs. "
         f"Federated fine-tuning: {FT_ROUNDS} rounds x {LOCAL_EPOCHS} local epoch(s), CKKS on, DP target eps={EPSILON}.")
print(setup)
with open("logs/results_summary_dp.md", "w") as f:
    f.write(setup + "\n\n" + df.round(4).to_markdown(index=False) + "\n")
save_results()
print(f"total notebook time {(time.time()-T_START)/3600:.1f} h")
df.round(4)
''')

md(r'''
**Done.** Download `fedmed_dp_results.zip` (Output tab) and unzip it in the repo root. It adds
`logs/test_results_dp.json`, `logs/results_summary_dp.md`, the per-run logs, and the checkpoints
(`checkpoints/public_pretrained.pth`, `checkpoints/ft_*/best_model.pth`) without touching run 1's files.
''')

nb = nbf.v4.new_notebook(cells=cells, metadata=main["metadata"])
nbf.validate(nb)
nbf.write(nb, OUT)
print(f"wrote {OUT}: {len(cells)} cells")
