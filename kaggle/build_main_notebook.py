"""Builds kaggle/fedmed_kaggle.ipynb (main experiment). Usage: python kaggle/build_main_notebook.py [out.ipynb]"""
import sys
import nbformat as nbf

OUT = sys.argv[1] if len(sys.argv) > 1 else "kaggle/fedmed_kaggle.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r'''
# FedMed on Kaggle: federated 3D brain-tumour segmentation
### Centralized baseline vs. FedAvg vs. FedAvg + CKKS encryption vs. FedAvg + CKKS + DP-SGD, scored on a held-out test set

This notebook does everything on Kaggle: clone the code, unpack BraTS 2021, run the unit tests, a smoke test, the four experiments, the final test-set scoring, and save the results.

---
## Step-by-step: from your laptop to a finished Kaggle run

### A. Put the code on GitHub (on your laptop, once)
The code is committed on the local branch `fedmed-real-privacy`. You (`akhilcodi5`) are a collaborator on the public team repo
`laiba-razi/fedmed_group2`, so push the branch there. No fork is needed, and `main` isn't touched.

1. **Check which GitHub account your SSH key logs in as**:
   ```bash
   ssh -T git@github.com            # must say: "Hi akhilcodi5! ..."
   ```
2. **Push the branch over SSH**:
   ```bash
   cd "~/Documents/placement prep/fedmed_group2"
   git remote set-url origin git@github.com:laiba-razi/fedmed_group2.git
   git push -u origin fedmed-real-privacy
   ```
3. Check that `https://github.com/laiba-razi/fedmed_group2/tree/fedmed-real-privacy` shows `kaggle/fedmed_kaggle.ipynb`.
   Optional: open a pull request `fedmed-real-privacy -> main` so your teammates can review it.

### B. Set up the Kaggle notebook (in the browser)
5. Kaggle → **Create → New Notebook**. Then **File → Import Notebook** and upload `kaggle/fedmed_kaggle.ipynb` from your laptop, or use its GitHub link.
6. Right sidebar → **Session options**:
   - **Accelerator: GPU T4 ×2**
   - **Internet: On**. Kaggle asks for a one-time phone verification the first time.
7. Right sidebar → **Add Input** → search **"BRaTS 2021 Task 1 Dataset"** (by *dschettler8845*) → **Add**.
   It appears at `/kaggle/input/datasets/dschettler8845/brats-2021-task1` (cell 3 also searches other mount points). It contains 3 tar archives, 13.4 GB in total:
   - `BraTS2021_Training_Data.tar`: 1,251 cases, each a folder with `_flair/_t1/_t1ce/_t2/_seg.nii.gz`. The labels are 1 = necrotic core, 2 = edema, 4 = enhancing; the code maps 4 → 3.
   - `BraTS2021_00495.tar`, `BraTS2021_00621.tar`: two single cases distributed separately. They're extracted too.
8. The **Settings** cell below already points at `laiba-razi/fedmed_group2`, branch `fedmed-real-privacy`. The defaults are sized for one 12-hour session.

### C. Run
9. **Interactive check (~15 min)**: click **Run All**. Watch cells 1–7, which run setup, extraction, unit tests and the 2-round smoke test. The smoke-test cell prints a **time estimate** for the full experiment. If it says the plan won't fit in 12 h, lower `ROUNDS` or `MAX_CASES`.
   When the smoke test passes, **stop** the session (the ■ button, or Run → Stop session). The long runs go in the background next.
10. **Background run**: top right **Save Version** → **Save & Run All (Commit)** → **Save**. If the Advanced settings offer to always save output (even if the notebook fails), turn that on.
    You can close the browser. Kaggle runs up to 12 h. The free GPU quota is about 30 h per week.
11. Follow progress in **Your Work → this notebook → Versions → Logs**. Each experiment zips its results as soon as it finishes, so a timeout keeps the finished parts.

### D. Collect the results
12. Open the finished version → **Output** tab → download **`fedmed_results.zip`**.
13. On your laptop, from the repo root:
    ```bash
    unzip -o ~/Downloads/fedmed_results.zip
    python -m backend.api                       # terminal 1
    cd frontend && npm install && npm run dev   # terminal 2 → http://localhost:5173
    ```
    The dashboard shows the FedAvg + CKKS run. The MRI viewer shows a held-out test case with ground truth vs. centralized vs. federated predictions.
14. Use the numbers printed in **cell 14** (or `logs/results_summary.md`) in your CV and README. The headline figure is the **TEST Dice**.

---
''')

md("## Settings: edit this cell")
code(r'''
REPO = "https://github.com/laiba-razi/fedmed_group2.git"   # team repo (public); branch below holds this work
BRANCH = "fedmed-real-privacy"
PRIVATE_REPO = False       # True -> add your GitHub token as a Kaggle secret named GITHUB_TOKEN (Add-ons -> Secrets)

KAGGLE_DATASET_DIR = "/kaggle/input/datasets/dschettler8845/brats-2021-task1"
DATA_DIR = "/tmp/brats2021"            # extracted cases (scratch disk; NOT saved as output)
WORK_DIR = "/kaggle/working/fedmed"    # code + logs + checkpoints
OUTPUT_DIR = "/kaggle/working"         # what Kaggle keeps

MAX_CASES = 240          # cases used: 15% held-out TEST, rest split over 3 hospitals (80/20 train/val). 0 = all 1,251
ROUNDS = 15              # FL rounds; the centralized baseline trains ROUNDS * LOCAL_EPOCHS epochs
LOCAL_EPOCHS = 1
EPSILON = 3.2            # DP-SGD target epsilon over the whole run (delta = 1e-5)
PATCH = "128,128,128"    # training patch / sliding-window ROI; "96,96,96" if the GPU runs out of memory

RUN_SMOKE_TEST = True
RUN_CENTRALIZED = True
RUN_FL_PLAIN = True
RUN_FL_HE = True
RUN_FL_HE_DP = True
RUN_TEST_EVAL = True

EXTRA_ENV = {}           # any other FEDMED_* overrides, e.g. {"FEDMED_LR": "2e-4"}
''')

md("## 1. Get the code")
code(r'''
import os, subprocess, time
T_START = time.time()
url = REPO
if PRIVATE_REPO:
    from kaggle_secrets import UserSecretsClient
    url = REPO.replace("https://", "https://" + UserSecretsClient().get_secret("GITHUB_TOKEN") + "@")
if os.path.isdir(os.path.join(WORK_DIR, ".git")):
    subprocess.run(["git", "-C", WORK_DIR, "pull", "-q", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "-b", BRANCH, url, WORK_DIR], check=True)   # the token is never printed
os.chdir(WORK_DIR)
print(subprocess.run(["git", "log", "--oneline", "-1"], capture_output=True, text=True).stdout)
''')

md("## 2. Install dependencies, make certificates, check the GPU\n"
   "Works on Kaggle's Python 3.13 image (TenSEAL 0.3.18 ships 3.13 wheels). Kaggle's own CUDA PyTorch and NumPy are "
   "pinned during the install, so pip can add packages but can't swap out the GPU build.")
code(r'''
import sys
import importlib.metadata as im
print(sys.version)
pins = {}
for pkg in ("torch", "numpy"):
    try:
        pins[pkg] = im.version(pkg)
    except im.PackageNotFoundError:
        pass
with open("/tmp/fedmed_constraints.txt", "w") as f:
    f.writelines(f"{k}=={v}\n" for k, v in pins.items())
print("keeping Kaggle's", pins)
PKGS = ["flwr", "monai", "nibabel", "tenseal", "opacus", "tabulate", "pytest"]
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/fedmed_constraints.txt", *PKGS],
                   capture_output=True, text=True)
if r.returncode != 0:
    print(r.stdout[-2000:], r.stderr[-3000:])
    raise RuntimeError("pip could not install FedMed's dependencies alongside Kaggle's torch/numpy (see above)")
print({p: im.version(p) for p in ("tenseal", "opacus", "flwr", "monai", "nibabel")})
r = subprocess.run([sys.executable, "-c", "import tenseal, opacus, flwr, monai, nibabel"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]
r = subprocess.run(["bash", "backend/privacy/generate_certs.sh", "3"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-1500:]
print("certs:", sorted(os.listdir("backend/privacy/.certs")))

import torch
N_GPUS = torch.cuda.device_count()
print("torch", torch.__version__, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(N_GPUS)])
assert N_GPUS > 0, "No GPU: Session options -> Accelerator -> GPU T4 x2"
''')

md(r'''
## 3. Unpack BraTS 2021 (stream the tar archives, keep only the cases needed)
The archives are read once as a stream. With `MAX_CASES > 0`, a deterministic subset (hash of the case id, about 20% more than needed) is written to `DATA_DIR`. The loader then picks exactly `MAX_CASES` from it. Files are placed as `DATA_DIR/<case>/<case>_<modality>.nii.gz` whatever the folder layout inside the tar.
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

def keep_case(case_id):
    if not MAX_CASES:
        return True
    frac = min(1.0, 1.2 * MAX_CASES / TOTAL_CASES)
    return int(hashlib.md5(case_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac

def extract(dataset_dir, out_dir):
    out = Path(out_dir)
    marker = out / f".extracted_{MAX_CASES}"
    if marker.exists():
        print("already extracted:", out); return
    tars = sorted(glob.glob(os.path.join(dataset_dir, "*.tar")), key=lambda p: "Training_Data" not in p)  # main archive first
    total_gb = sum(os.path.getsize(t) for t in tars) / 1e9
    need_gb = total_gb * (min(1.0, 1.2 * MAX_CASES / TOTAL_CASES) if MAX_CASES else 1.0) * 1.05
    out.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out).free / 1e9
    print(f"archives {total_gb:.1f} GB | need ~{need_gb:.1f} GB | free {free_gb:.0f} GB on {out}")
    assert free_gb > need_gb, "Not enough scratch disk: lower MAX_CASES"
    t0, n_files = time.time(), 0
    for tar_path in tars:
        print(f"streaming {os.path.basename(tar_path)} ({os.path.getsize(tar_path)/1e9:.1f} GB)...")
        with tarfile.open(tar_path, mode="r|*") as tf:
            for m in tf:
                match = FILE_RE.search(os.path.basename(m.name)) if m.isfile() else None
                if not match or not keep_case(match.group(1)):
                    continue
                dst = out / match.group(1) / os.path.basename(m.name)
                dst.parent.mkdir(exist_ok=True)
                with tf.extractfile(m) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
                n_files += 1
                if n_files % 500 == 0:
                    print(f"  {n_files} files, {time.time()-t0:.0f}s")
    complete = [d for d in out.iterdir() if d.is_dir() and len(list(d.glob("*.nii*"))) == 5]
    print(f"extracted {n_files} files -> {len(complete)} complete cases in {time.time()-t0:.0f}s")
    marker.touch()

extract(find_dataset_dir(), DATA_DIR)
''')

md("## 4. Configure the run and check the splits")
code(r'''
os.environ.update({
    "FEDMED_DATASET_ROOT": DATA_DIR,
    "FEDMED_MAX_CASES": str(MAX_CASES),
    "FEDMED_PATCH": PATCH,
    "FEDMED_WORKERS": "0",               # load in each hospital process: forked loader workers aborted on Kaggle (CUDA + fork), and 4 cores are shared by 3 hospitals anyway
    "FEDMED_CACHE_RATE": "0.2",          # three hospital processes share the RAM
    "FEDMED_TEST_FRACTION": "0.15",
    **EXTRA_ENV,
})
check = r"""
from backend.federated.dataset import get_patient_files, split_test, split_client
p = get_patient_files(); pool, test = split_test(p)
print(f"{len(p)} cases ({p[0]['case_id']} ...): {len(test)} held-out TEST, {len(pool)} for hospitals")
for k in range(3):
    tr, va = split_client(k, 3, patients=p); print(f"  hospital {k+1}: {len(tr)} train / {len(va)} val")
print("channels:", [os.path.basename(x) for x in p[0]['image']], "label:", os.path.basename(p[0]['label']))
"""
_ = subprocess.run([sys.executable, "-c", "import os\n" + check], check=True)
''')

md("## 5. Unit tests (region Dice, partitions, CKKS = FedAvg and server can't decrypt, mutual TLS)")
code(r'''
r = subprocess.run([sys.executable, "-m", "pytest", "test_federated.py", "-q", "-rf", "--tb=short", "-p", "no:cacheprovider",
                    "-W", "ignore::DeprecationWarning"], capture_output=True, text=True)
out = r.stdout
if r.returncode != 0:
    start = out.find("FAILURES")
    print(out[max(0, start - 40):][-8000:] if start >= 0 else out[-8000:])
    print(r.stderr[-2000:])
    raise RuntimeError("Unit tests failed: the traceback above shows which assertion and why.")
print(out.strip().splitlines()[-1])
''')

md("## 6. Helpers: run a command with live filtered logs; save results after every experiment")
code(r'''
import json
KEEP = re.compile(r"global Dice|Exit codes|Epoch \d+/\d+ \||TEST Dice|DP-SGD: noise|Scoring on|Error|Traceback|Killed|SIGKILL|out of memory")

import signal
ERR = re.compile(r"Error|Exception|Traceback|crashed|refused|address already|Errno|Killed|SIGKILL|Aborted|out of memory")

def _is_fedmed_process(argv):
    """True only for Python processes that ARE a FedMed launcher/server/hospital/TenSEAL helper."""
    if len(argv) < 2 or not os.path.basename(argv[0]).startswith("python"):
        return False
    rest = argv[1:]
    if os.path.basename(rest[0]) == "launch_federated.py":
        return True
    if "-m" in rest and rest.index("-m") + 1 < len(rest) and rest[rest.index("-m") + 1].startswith("backend.federated."):
        return True
    return "-c" in rest and "backend.federated.he_worker" in " ".join(rest)

def kill_leftovers():
    """Stop FedMed processes left over from an earlier (interrupted or failed) run in this session."""
    victims = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        if int(pid) == os.getpid():
            continue
        try:
            argv = [a.decode(errors="ignore") for a in open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0") if a]
        except OSError:
            continue
        if _is_fedmed_process(argv):
            victims.append(int(pid))
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in victims:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        if victims:
            time.sleep(3)
    if victims:
        print(f"stopped {len(victims)} leftover FedMed process(es) from an earlier run")

def run(cmd, log_name):
    """Run a command, stream the important lines, keep the full log in logs/.
    Interrupting the cell stops the command AND every process it started."""
    kill_leftovers()
    os.makedirs("logs", exist_ok=True)
    t0 = time.time()
    with open(f"logs/{log_name}.log", "w") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             start_new_session=True)          # own process group: server + hospitals + helpers
        try:
            for line in p.stdout:
                log.write(line)
                if KEEP.search(line):
                    print(line.rstrip()[-220:], flush=True)
            p.wait()
        except KeyboardInterrupt:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    break
                time.sleep(5)
            print(f"[{log_name}] interrupted: stopped it and every process it started")
            raise
    print(f"[{log_name}] exit {p.returncode} in {(time.time()-t0)/60:.1f} min")
    if p.returncode != 0:
        lines = open(f"logs/{log_name}.log").read().splitlines()
        key = [l for l in lines if ERR.search(l) and "Warning" not in l]
        print("---- error lines ----"); print("\n".join(key[-30:]))
        print("---- last 25 lines of the log ----"); print("\n".join(lines[-25:]))
        raise RuntimeError(f"{log_name} failed: see the error lines above (full log: logs/{log_name}.log)")

def save_results():
    """Zip logs + checkpoints into the notebook output (done after every experiment)."""
    shutil.make_archive(os.path.join(OUTPUT_DIR, "fedmed_results"), "zip", WORK_DIR, "logs")
    if os.path.isdir("checkpoints"):
        with __import__("zipfile").ZipFile(os.path.join(OUTPUT_DIR, "fedmed_results.zip"), "a") as z:
            for f in glob.glob("checkpoints/**/*.pth", recursive=True):
                if "global_model_round_" not in f:      # keep best/centralized models only
                    z.write(f)
    print("saved", os.path.join(OUTPUT_DIR, "fedmed_results.zip"),
          f"({os.path.getsize(os.path.join(OUTPUT_DIR, 'fedmed_results.zip'))/1e6:.1f} MB)")

FL = [sys.executable, "launch_federated.py", "--epochs", str(LOCAL_EPOCHS), "--gpus", str(N_GPUS)]
''')

md("## 7. Smoke test: 2 rounds with CKKS on, plus a time estimate for the full plan")
code(r'''
if RUN_SMOKE_TEST:
    run(FL + ["--rounds", "2", "--he", "--name", "smoke"], "smoke")
    s = json.load(open("logs/smoke.json"))
    per_round = s["elapsed_seconds"] / max(1, s["num_rounds_completed"])
    fl = ROUNDS * per_round
    est = {"centralized (rough)": 1.2 * fl if RUN_CENTRALIZED else 0, "fl_plain": 0.8 * fl if RUN_FL_PLAIN else 0,
           "fl_he": fl if RUN_FL_HE else 0, "fl_he_dp": 2.0 * fl if RUN_FL_HE_DP else 0}
    for k, v in est.items():
        print(f"  {k:20s} ~{v/60:5.0f} min")
    used = (time.time() - T_START) / 3600
    total = sum(est.values()) / 3600 + used
    print(f"Estimated total incl. setup: {total:.1f} h of the 12 h limit"
          + ("  -> lower ROUNDS or MAX_CASES!" if total > 11 else "  -> OK"))
    # Memory: sum of every FedMed process's PEAK (server, 3 hospitals, their TenSEAL helpers).
    # Peaks don't all happen at once, so this over-estimates, i.e. it errs on the safe side.
    last = [r for r in s["rounds"] if r.get("clients")][-1]
    procs = {"server": last.get("server_peak_rss_mb", 0) + last.get("server_he_helper_peak_rss_mb", 0)}
    for c in last["clients"]:
        procs[c["name"]] = c.get("peak_rss_mb", 0) + c.get("he_helper_peak_rss_mb", 0)
    ram_gb = int(open("/proc/meminfo").readline().split()[1]) / 1024 ** 2
    peak_gb = sum(procs.values()) / 1024
    print("Peak RAM per process (GB):", {k: round(v / 1024, 1) for k, v in procs.items()})
    print(f"Peak RAM, all FedMed processes: {peak_gb:.1f} GB of {ram_gb:.0f} GB"
          + ("  -> too close: lower MAX_CASES or add EXTRA_ENV {'FEDMED_CACHE_RATE': '0.1'}" if peak_gb > 0.75 * ram_gb else "  -> OK"))
    shutil.rmtree("checkpoints/smoke", ignore_errors=True)
''')

md("## 8. Centralized baseline (all hospitals' training cases pooled; same model, budget and evaluation)")
code(r'''
if RUN_CENTRALIZED:
    run([sys.executable, "-m", "backend.federated.centralized", "--epochs", str(ROUNDS * LOCAL_EPOCHS)], "centralized")
    save_results()
''')

md("## 9. Federated: FedAvg (mutual TLS)")
code(r'''
if RUN_FL_PLAIN:
    run(FL + ["--rounds", str(ROUNDS), "--name", "fl_plain"], "fl_plain")
    save_results()
''')

md("## 10. Federated: FedAvg + CKKS homomorphic aggregation (server sees ciphertext only)")
code(r'''
if RUN_FL_HE:
    run(FL + ["--rounds", str(ROUNDS), "--he", "--name", "fl_he"], "fl_he")
    save_results()
''')

md("## 11. Federated: FedAvg + CKKS + DP-SGD (Opacus, RDP accountant)")
code(r'''
if RUN_FL_HE_DP:
    run(FL + ["--rounds", str(ROUNDS), "--he", "--dp", "--epsilon", str(EPSILON), "--name", "fl_he_dp"], "fl_he_dp")
    save_results()
''')

md("## 12. Final scoring on the held-out TEST cases (each model selected on validation, scored once on test)")
code(r'''
if RUN_TEST_EVAL:
    runs = [n for n, on in [("fl_plain", RUN_FL_PLAIN), ("fl_he", RUN_FL_HE), ("fl_he_dp", RUN_FL_HE_DP)] if on]
    run([sys.executable, "-m", "backend.federated.evaluate_test", "--runs", *runs]
        + ([] if RUN_CENTRALIZED else ["--no-centralized"]), "test_eval")
    save_results()
''')

md("## 13. Prepare files for the local dashboard and MRI viewer")
code(r'''
for run_name in ["fl_he", "fl_he_dp", "fl_plain"]:
    if os.path.exists(f"logs/{run_name}.json") and os.path.exists(f"checkpoints/{run_name}/best_model.pth"):
        shutil.copy(f"logs/{run_name}.json", "logs/fl_metrics.json")                 # dashboard
        shutil.copy(f"checkpoints/{run_name}/best_model.pth", "checkpoints/best_model.pth")   # viewer
        print("dashboard/viewer will show:", run_name); break
# Pre-render the viewer's held-out test case (image + ground truth + both models' predictions)
# so the MRI viewer works on your laptop without the 13 GB dataset.
_ = subprocess.run([sys.executable, "-c", "from backend.viewer import load_case; d = load_case(); "
                    "print('viewer case:', d['case_id'], 'models:', [k for k in d if k.startswith('pred_')])"], check=True)
''')

md("## 14. Results")
code(r'''
import pandas as pd
rows = []
test = json.load(open("logs/test_results.json"))["models"] if os.path.exists("logs/test_results.json") else {}
def add(name, val_best, sel, extra):
    t = test.get(name, {})
    rows.append({"setting": name, "selected": sel, "val_dice": val_best,
                 "TEST_dice": t.get("dice_mean"), "TEST_WT": t.get("dice_wt"), "TEST_TC": t.get("dice_tc"),
                 "TEST_ET": t.get("dice_et"), **extra})
if os.path.exists("logs/centralized_metrics.json"):
    c = json.load(open("logs/centralized_metrics.json")); b = max(c["epochs"], key=lambda e: e["dice_score"])
    add("centralized", b["dice_score"], f"epoch {b['epoch']}", {})
for n in ["fl_plain", "fl_he", "fl_he_dp"]:
    if not os.path.exists(f"logs/{n}.json"):
        continue
    d = json.load(open(f"logs/{n}.json")); r = [x for x in d["rounds"] if "dice_score" in x]
    if r:
        b = max(r, key=lambda x: x["dice_score"])
        add(n, b["dice_score"], f"round {b['round']}", {"eps_selected_model": b.get("dp_epsilon"),
            "cipher_MB/hospital": b.get("he_ciphertext_mb_per_client")})
df = pd.DataFrame(rows)
n_test = json.load(open("logs/test_results.json"))["num_test_cases"] if test else 0
setup = (f"BraTS 2021 (= BraTS 2023 GLI training cases), {MAX_CASES or 1251} cases, {n_test} held-out test cases, "
         f"3 hospitals, patch {PATCH}, {ROUNDS} rounds x {LOCAL_EPOCHS} local epoch(s), DP target eps={EPSILON}")
print(setup)
with open("logs/results_summary.md", "w") as f:
    f.write(setup + "\n\n" + df.round(4).to_markdown(index=False) + "\n")
save_results()
print(f"total notebook time {(time.time()-T_START)/3600:.1f} h")
df.round(4)
''')

md(r'''
**Done.** Download `fedmed_results.zip` from the **Output** tab, unzip it in the repo root, and run the dashboard locally (step D in the guide at the top).

How to quote the result: *"On a held-out test set of N BraTS cases, the federated model with CKKS-encrypted aggregation reached a mean region Dice of X (WT/TC/ET …) vs. Y for the centralized model trained on pooled data. With DP-SGD at ε = 3.2 it reached Z."*
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.validate(nb)
nbf.write(nb, OUT)
print(f"wrote {OUT}: {len(cells)} cells")
