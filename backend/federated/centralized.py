"""
FedMed - centralized baseline: the same model, loss, transforms and evaluation as
the federated run, trained on the POOLED train splits of all hospitals and scored
on the pooled val splits. This is the "if hospitals could share data" upper bound.

    python -m backend.federated.centralized --epochs 5
"""

import argparse
import json
import logging
import time

import torch

from backend.federated import config as C
from backend.federated.client import unpack_batch
from backend.federated.dataset import get_centralized_dataloaders
from backend.federated.losses import get_loss_function
from backend.federated.metrics import evaluate_model
from backend.federated.model import create_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FedMedCentralized")


def main(epochs: int = C.NUM_EPOCHS):
    device = torch.device(C.DEVICE if (C.DEVICE != "cuda" or torch.cuda.is_available()) else "cpu")
    train_loader, val_loader = get_centralized_dataloaders()
    model = create_model().to(device)
    loss_fn = get_loss_function()
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LEARNING_RATE)

    history, best, t0 = [], -1.0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            images, labels = unpack_batch(batch, device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
        result = evaluate_model(model, val_loader, device, loss_fn)
        entry = {"epoch": epoch, "train_loss": running / max(len(train_loader), 1),
                 "val_loss": result["val_loss"], "dice_score": result["dice_mean"],
                 "dice_wt": result["dice_wt"], "dice_tc": result["dice_tc"], "dice_et": result["dice_et"]}
        history.append(entry)
        if entry["dice_score"] > best:
            best = entry["dice_score"]
            torch.save(model.state_dict(), C.CENTRALIZED_MODEL_PATH)
        logger.info(f"Epoch {epoch}/{epochs} | train {entry['train_loss']:.4f} | val {entry['val_loss']:.4f} | "
                    f"Dice {entry['dice_score']:.4f} (WT {entry['dice_wt']:.3f} TC {entry['dice_tc']:.3f} ET {entry['dice_et']:.3f})")
        C.CENTRALIZED_METRICS_FILE.write_text(json.dumps({
            "project": C.PROJECT_NAME, "mode": "centralized", "epochs_planned": epochs,
            "best_dice_score": best, "elapsed_seconds": round(time.time() - t0, 1),
            "train_cases": len(train_loader.dataset), "val_cases": len(val_loader.dataset),
            "epochs": history}, indent=2))
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=C.NUM_EPOCHS,
                    help="use rounds x local epochs of the FL run for a like-for-like comparison")
    main(ap.parse_args().epochs)
