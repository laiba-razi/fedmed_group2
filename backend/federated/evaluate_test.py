"""
FedMed - final scoring on the held-out TEST cases.

Model selection happened on the validation cases (best epoch / best round). This
script scores each SELECTED model once on test cases that no hospital trained on
and no selection step ever looked at, so the reported numbers are unbiased.

    python -m backend.federated.evaluate_test --runs fl_plain fl_he fl_he_dp
        centralized       : checkpoints/centralized_best.pth
        public_pretrained : checkpoints/public_pretrained.pth
        <run>       : checkpoints/<run>/best_model.pth   (written by launch_federated.py --name <run>)
Writes logs/test_results.json.
"""

import argparse
import json
import logging
import time

import torch

from backend.federated import config as C
from backend.federated.dataset import get_test_dataloader
from backend.federated.losses import get_loss_function
from backend.federated.metrics import evaluate_model
from backend.federated.model import create_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FedMedTest")


def checkpoint_for(run: str):
    if run == "centralized":
        return C.CENTRALIZED_MODEL_PATH
    if run == "public_pretrained":
        return C.PUBLIC_PRETRAINED_PATH
    return C.CHECKPOINT_DIR / run / C.BEST_MODEL_NAME


def main(runs, out_file=C.METRICS_DIR / "test_results.json"):
    device = torch.device(C.DEVICE if (C.DEVICE != "cuda" or torch.cuda.is_available()) else "cpu")
    loader = get_test_dataloader()
    n = len(loader.dataset)
    if n == 0:
        raise SystemExit("No test cases: set FEDMED_TEST_FRACTION > 0.")
    logger.info(f"Scoring on {n} held-out test cases")
    results = {"num_test_cases": n, "test_case_ids": [c["case_id"] for c in loader.dataset.data], "models": {}}
    loss_fn = get_loss_function()
    for run in runs:
        ckpt = checkpoint_for(run)
        if not ckpt.exists():
            logger.warning(f"{run}: no checkpoint at {ckpt}, skipped")
            continue
        model = create_model().to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        t0 = time.time()
        r = evaluate_model(model, loader, device, loss_fn)
        r["seconds"] = round(time.time() - t0, 1)
        r["checkpoint"] = str(ckpt)
        results["models"][run] = r
        logger.info(f"{run:12s} TEST Dice {r['dice_mean']:.4f} (WT {r['dice_wt']:.3f} TC {r['dice_tc']:.3f} ET {r['dice_et']:.3f})")
        out_file.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["fl_plain", "fl_he", "fl_he_dp"],
                    help="federated run names (launch_federated.py --name)")
    ap.add_argument("--no-centralized", action="store_true")
    ap.add_argument("--out", default="test_results.json", help="file name under logs/")
    a = ap.parse_args()
    main(([] if a.no_centralized else ["centralized"]) + a.runs, out_file=C.METRICS_DIR / a.out)
