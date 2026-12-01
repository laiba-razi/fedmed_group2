"""
FedMed - hospital node (Flower NumPyClient).

Per round:
  1. receive the global model: plaintext in round 1, otherwise the server's
     homomorphic SUM of encrypted updates, which this hospital decrypts and
     divides by the total sample count (FedAvg);
  2. train locally (AdamW + DiceCE). With DP on, this is Opacus DP-SGD:
     per-sample gradient clipping + Gaussian noise, with an RDP accountant that
     tracks the epsilon spent across ALL rounds;
  3. send back Enc(n_k * w_k) (HE on) or w_k (HE off);
  4. evaluate the global model on the local validation split with
     sliding-window inference and BraTS region Dice (WT/TC/ET).
"""

import argparse
import logging
import time
import warnings
from typing import Dict, List, Tuple

import flwr as fl
import numpy as np
import torch
import torch.nn as nn

from backend.federated import config as C
from backend.federated.dataset import get_client_dataloader
from backend.federated.losses import get_loss_function
from backend.federated.metrics import evaluate_model
from backend.federated.model import apply_trainable, create_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FedMedClient")


# ============================================================
# Parameter helpers
# ============================================================

def get_model_parameters(model: nn.Module) -> List[np.ndarray]:
    return [val.detach().cpu().numpy() for val in model.state_dict().values()]


def set_model_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    state = model.state_dict()
    if len(parameters) != len(state):
        raise ValueError(f"Expected {len(state)} tensors, got {len(parameters)}")
    new_state = {k: torch.as_tensor(np.asarray(v)).to(state[k].dtype) for k, v in zip(state.keys(), parameters)}
    model.load_state_dict(new_state, strict=True)


def unpack_batch(batch, device):
    """MONAI patch sampling can yield a list of dicts; normalise to (images, labels)."""
    if isinstance(batch, list):
        images = torch.cat([b["image"] for b in batch], dim=0)
        labels = torch.cat([b["label"] for b in batch], dim=0)
    elif isinstance(batch, dict):
        images, labels = batch["image"], batch["label"]
    else:
        raise TypeError(f"Unexpected batch type: {type(batch)}")
    return images.to(device), labels.to(device)


# ============================================================
# Client
# ============================================================

class FedMedClient(fl.client.NumPyClient):

    def __init__(self, client_id: int = 0, num_clients: int = C.NUM_CLIENTS,
                 local_epochs: int = C.LOCAL_EPOCHS, num_rounds: int = C.NUM_ROUNDS,
                 he_enabled: bool = C.HE_ENABLED, dp_enabled: bool = C.DP_ENABLED):
        self.client_id = client_id
        self.local_epochs = local_epochs
        self.device = torch.device(C.DEVICE if (C.DEVICE != "cuda" or torch.cuda.is_available()) else "cpu")
        logger.info(f"Hospital {client_id + 1}/{num_clients} on {self.device} (HE={he_enabled}, DP={dp_enabled})")

        self.model = create_model().to(self.device)          # plain nn.Module: weights live here
        self.num_trainable = apply_trainable(self.model, C.TRAINABLE)   # "head" freezes all but the output block
        self.loss_function = get_loss_function()
        self.train_loader, self.val_loader = get_client_dataloader(client_id=client_id, num_clients=num_clients)
        self.num_train = len(self.train_loader.dataset)
        self.num_val = len(self.val_loader.dataset)
        self.templates = get_model_parameters(self.model)    # shapes/dtypes for HE unpacking

        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=C.LEARNING_RATE)
        self.train_module = self.model
        self.privacy_engine = None
        if dp_enabled:
            self._make_private(total_epochs=num_rounds * local_epochs)

        self.he_ctx = None
        if he_enabled:
            from backend.federated import he
            self.he = he
            self.he_ctx = he.load_client_context()

    # ---------------------------------------------------------------- DP
    def _make_private(self, total_epochs: int) -> None:
        from opacus import PrivacyEngine
        from opacus.validators import ModuleValidator

        errors = ModuleValidator.validate(self.model, strict=False)
        if errors:
            raise RuntimeError(f"Model is not DP-compatible: {errors}")
        self.privacy_engine = PrivacyEngine(accountant="rdp")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.train_module, self.optimizer, self.train_loader = self.privacy_engine.make_private_with_epsilon(
                module=self.model,
                optimizer=self.optimizer,
                data_loader=self.train_loader,
                target_epsilon=C.DP_TARGET_EPSILON,
                target_delta=C.DP_TARGET_DELTA,
                epochs=total_epochs,
                max_grad_norm=C.DP_MAX_GRAD_NORM,
                grad_sample_mode="functorch",   # per-sample grads for Conv3d, ConvTranspose3d, PReLU
                poisson_sampling=False,         # fixed batches: 3D volumes can't form empty batches
            )
        self.noise_multiplier = float(self.optimizer.noise_multiplier)
        logger.info(f"[Client {self.client_id}] DP-SGD: noise_multiplier={self.noise_multiplier:.3f}, "
                    f"C={C.DP_MAX_GRAD_NORM}, target (eps={C.DP_TARGET_EPSILON}, delta={C.DP_TARGET_DELTA}) "
                    f"over {total_epochs} epochs")

    def _epsilon(self) -> float:
        return float(self.privacy_engine.get_epsilon(C.DP_TARGET_DELTA)) if self.privacy_engine else 0.0

    # ---------------------------------------------------------------- params
    def _load_global(self, parameters: List[np.ndarray], config: Dict) -> None:
        if config.get("params_format", "plain") == "ckks":
            weights = self.he.decrypt_average(self.he_ctx, parameters, float(config["weight_total"]), self.templates)
        else:
            weights = parameters
        set_model_parameters(self.model, weights)

    def get_parameters(self, config: Dict[str, str]) -> List[np.ndarray]:
        return get_model_parameters(self.model)

    # ---------------------------------------------------------------- fit
    def fit(self, parameters, config) -> Tuple[List[np.ndarray], int, Dict]:
        self._load_global(parameters, config)
        self.train_module.train()
        t0, epoch_losses = time.time(), []
        for epoch in range(self.local_epochs):
            running, batches = 0.0, 0
            for batch in self.train_loader:
                images, labels = unpack_batch(batch, self.device)
                if images.shape[0] == 0:
                    continue
                self.optimizer.zero_grad()
                loss = self.loss_function(self.train_module(images), labels)
                loss.backward()
                self.optimizer.step()
                running += loss.item()
                batches += 1
            epoch_losses.append(running / max(batches, 1))
            logger.info(f"[Client {self.client_id}] epoch {epoch + 1}/{self.local_epochs} loss {epoch_losses[-1]:.4f}")

        metrics = {
            "client_id": self.client_id,
            "trainable_params": self.num_trainable,
            "train_loss": float(np.mean(epoch_losses)),
            "num_train": self.num_train,
            "train_seconds": round(time.time() - t0, 2),
        }
        if self.privacy_engine:
            metrics["dp_epsilon"] = self._epsilon()
            metrics["dp_noise_multiplier"] = self.noise_multiplier

        weights = get_model_parameters(self.model)
        if self.he_ctx is not None:
            payload, stats = self.he.encrypt_weighted(self.he_ctx, weights, self.num_train)
            metrics.update(stats.as_metrics())
            metrics.update(self._memory())
            return payload, self.num_train, metrics
        metrics.update(self._memory())
        return weights, self.num_train, metrics

    def _memory(self) -> Dict[str, float]:
        from backend.federated.he import helper_peak_rss_mb, peak_rss_mb
        return {"peak_rss_mb": peak_rss_mb(), "he_helper_peak_rss_mb": helper_peak_rss_mb()}

    # ---------------------------------------------------------------- evaluate
    def evaluate(self, parameters, config) -> Tuple[float, int, Dict]:
        self._load_global(parameters, config)
        result = evaluate_model(self.model, self.val_loader, self.device, self.loss_function)

        # The server can't decrypt the global model when HE is on, so hospital 1 keeps
        # the decrypted copy of every round's global model (each hospital could).
        if self.client_id == 0 and "server_round" in config:
            C.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(self.model.state_dict(), C.CHECKPOINT_DIR / f"global_model_round_{int(config['server_round'])}.pth")

        metrics = {"client_id": self.client_id, "num_val": self.num_val,
                   **{k: v for k, v in result.items() if k.startswith("dice_")}}
        logger.info(f"[Client {self.client_id}] val loss {result['val_loss']:.4f} | Dice mean {result['dice_mean']:.4f} "
                    f"(WT {result['dice_wt']:.3f} TC {result['dice_tc']:.3f} ET {result['dice_et']:.3f})")
        return float(result["val_loss"]), self.num_val, metrics


# ============================================================
# Entry point
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="FedMed hospital node")
    parser.add_argument("--client-id", type=int, default=0)
    parser.add_argument("--num-clients", type=int, default=C.NUM_CLIENTS)
    parser.add_argument("--num-rounds", type=int, default=C.NUM_ROUNDS, help="for the DP budget")
    parser.add_argument("--server-address", type=str, default=C.SERVER_ADDRESS)
    parser.add_argument("--epochs", type=int, default=C.LOCAL_EPOCHS)
    args = parser.parse_args()

    client = FedMedClient(client_id=args.client_id, num_clients=args.num_clients,
                          local_epochs=args.epochs, num_rounds=args.num_rounds)

    from backend.federated import mtls
    if C.MTLS_ENABLED:
        ca, key, cert = mtls.client_credentials(args.client_id)
        mtls.present_client_certificate(key, cert)
    else:
        ca = (C.CERTS_DIR / "ca.crt").read_bytes()

    logger.info(f"Hospital {args.client_id + 1} connecting to {args.server_address} (mTLS={C.MTLS_ENABLED})")
    fl.client.start_client(
        server_address=args.server_address,
        client=client.to_client(),
        root_certificates=ca,
        grpc_max_message_length=C.GRPC_MAX_MESSAGE_LENGTH,
    )


if __name__ == "__main__":
    main()
