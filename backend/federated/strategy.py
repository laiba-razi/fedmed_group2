"""
FedMed - server strategy (FedAvg, optionally over CKKS ciphertexts).

HE off : sample-weighted FedAvg in plaintext; the server checkpoints each round.
HE on  : clients send Enc(n_k * w_k). The server only ADDS ciphertexts with the
         public CKKS context (it holds no secret key) and forwards the encrypted
         sum plus N = Σ n_k; hospitals decrypt and divide. The server never sees
         a plaintext weight, so it can't checkpoint: hospital 1 does that.

Every round is logged to logs/fl_metrics.json as ONE merged entry (train + eval +
per-hospital stats + privacy telemetry) for the dashboard.
"""

import json
import logging
import shutil
import time
from typing import Dict, List, Optional, Tuple, Union

import flwr as fl
import numpy as np
import torch
from flwr.common import (
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy

from backend.federated import config as C
from backend.federated.client import get_model_parameters
from backend.federated.model import create_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FedMedStrategy")

HOSPITAL_NAMES = ["Hospital 1 (St. Jude)", "Hospital 2 (Mayo Clinic)", "Hospital 3 (Charité Berlin)"]


class FedMedStrategy(fl.server.strategy.FedAvg):

    def __init__(self, he_enabled: bool = C.HE_ENABLED, metrics_file=C.METRICS_FILE,
                 checkpoint_dir=C.CHECKPOINT_DIR, num_rounds: int = C.NUM_ROUNDS,
                 fraction_fit: float = 1.0, fraction_evaluate: float = 1.0,
                 min_fit_clients: int = C.MIN_FIT_CLIENTS,
                 min_evaluate_clients: int = C.MIN_EVALUATE_CLIENTS,
                 min_available_clients: int = C.MIN_AVAILABLE_CLIENTS, **kwargs):
        # Every hospital starts from the same weights, sent in plaintext in round 1: seeded random
        # init, or a checkpoint (e.g. pretrained on public data) when FEDMED_INIT_CHECKPOINT is set.
        start = create_model()
        if C.INIT_CHECKPOINT:
            from backend.federated.model import load_checkpoint
            load_checkpoint(start, C.INIT_CHECKPOINT)
            logger.info(f"Federated training starts from {C.INIT_CHECKPOINT}")
        kwargs.setdefault("initial_parameters", ndarrays_to_parameters(get_model_parameters(start)))
        super().__init__(fraction_fit=fraction_fit, fraction_evaluate=fraction_evaluate,
                         min_fit_clients=min_fit_clients, min_evaluate_clients=min_evaluate_clients,
                         min_available_clients=min_available_clients, **kwargs)
        self.he_enabled = he_enabled
        self.metrics_file = metrics_file
        self.checkpoint_dir = checkpoint_dir
        self.num_rounds = num_rounds
        self.params_format = "plain"   # format of the CURRENT global parameters
        self.weight_total = 1.0         # N = Σ n_k of the last aggregation (HE)
        self.rounds: Dict[int, dict] = {}
        self.best_dice_score = 0.0
        self.best_round: Optional[int] = None
        self.started_at = time.time()
        self.he_ctx = None
        if he_enabled:
            from backend.federated import he
            self.he = he
            self.he_ctx = he.load_server_context()
        self._export_metrics_json(status="running")

    # ---------------------------------------------------------------- configure
    def _round_config(self, server_round: int) -> Dict[str, Scalar]:
        return {"server_round": server_round, "params_format": self.params_format,
                "weight_total": float(self.weight_total)}

    def configure_fit(self, server_round: int, parameters: Parameters,
                      client_manager: ClientManager) -> List[Tuple[ClientProxy, FitIns]]:
        if server_round == 1:
            # Hospitals take a while to load data; start round 1 with all of them. Later
            # rounds go ahead with min_fit_clients so one hospital dropping out can't stall training.
            client_manager.wait_for(self.min_available_clients, timeout=900)
        pairs = super().configure_fit(server_round, parameters, client_manager)
        for _, ins in pairs:
            ins.config.update(self._round_config(server_round))
        return pairs

    def configure_evaluate(self, server_round: int, parameters: Parameters,
                           client_manager: ClientManager) -> List[Tuple[ClientProxy, EvaluateIns]]:
        pairs = super().configure_evaluate(server_round, parameters, client_manager)
        for _, ins in pairs:
            ins.config.update(self._round_config(server_round))
        return pairs

    # ---------------------------------------------------------------- fit
    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, FitRes]],
                      failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]]
                      ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        logger.info(f"Round {server_round}: {len(results)} hospital updates, {len(failures)} failures")
        if not results:
            return None, {}

        total = sum(r.num_examples for _, r in results)
        entry = self.rounds.setdefault(server_round, {"round": server_round})
        entry.update({
            "active_clients": len(results),
            "failed_clients": len(failures),
            "train_loss": float(sum(r.num_examples * float(r.metrics.get("train_loss", 0.0)) for _, r in results) / total),
            "clients": self._merge_clients(entry.get("clients", []), [dict(r.metrics, num_examples=r.num_examples) for _, r in results]),
        })
        eps = [float(r.metrics["dp_epsilon"]) for _, r in results if "dp_epsilon" in r.metrics]
        if eps:
            entry["dp_epsilon"] = max(eps)          # worst-case hospital

        if self.he_enabled:
            # generator: decode one hospital's ciphertexts at a time (they're ~140 MB each)
            payloads = (parameters_to_ndarrays(r.parameters) for _, r in results)
            summed, seconds = self.he.aggregate_ciphertexts(self.he_ctx, payloads)
            self.weight_total, self.params_format = float(total), "ckks"
            sizes = [float(r.metrics.get("he_ciphertext_mb", 0.0)) for _, r in results]
            entry.update({"aggregation": "ckks_ciphertext_sum", "he_server_seconds": round(seconds, 3),
                          "he_ciphertext_mb_per_client": round(float(np.mean(sizes)), 3),
                          "he_num_ciphertexts": int(results[0][1].metrics.get("he_num_ciphertexts", len(summed)))})
            aggregated = ndarrays_to_parameters(summed)
            logger.info(f"Round {server_round}: summed {len(summed)} ciphertexts per client in {seconds:.2f}s "
                        f"(server has no secret key)")
        else:
            aggregated, _ = super().aggregate_fit(server_round, results, failures)
            self.params_format = "plain"
            entry["aggregation"] = "plaintext_fedavg"
            if aggregated is not None:
                self._save_checkpoint(parameters_to_ndarrays(aggregated), server_round)

        from backend.federated.he import helper_peak_rss_mb, peak_rss_mb
        entry["server_peak_rss_mb"] = peak_rss_mb()
        entry["server_he_helper_peak_rss_mb"] = helper_peak_rss_mb()
        self._export_metrics_json(status="running")
        return aggregated, {"train_loss": entry["train_loss"]}

    # ---------------------------------------------------------------- evaluate
    def aggregate_evaluate(self, server_round: int, results: List[Tuple[ClientProxy, EvaluateRes]],
                           failures) -> Tuple[Optional[float], Dict[str, Scalar]]:
        if not results:
            return None, {}
        total = sum(r.num_examples for _, r in results)

        def wavg(key):
            return float(sum(r.num_examples * float(r.metrics.get(key, 0.0)) for _, r in results) / total)

        entry = self.rounds.setdefault(server_round, {"round": server_round})
        entry.update({
            "val_loss": float(sum(r.num_examples * r.loss for _, r in results) / total),
            "dice_score": wavg("dice_mean"),     # headline: mean of WT/TC/ET, weighted by val cases
            "dice_wt": wavg("dice_wt"), "dice_tc": wavg("dice_tc"), "dice_et": wavg("dice_et"),
            "eval_clients": len(results),
            "clients": self._merge_clients(entry.get("clients", []),
                                           [dict(r.metrics, val_loss=r.loss) for _, r in results]),
        })
        if entry["dice_score"] > self.best_dice_score:
            self.best_dice_score, self.best_round = entry["dice_score"], server_round
            src = self.checkpoint_dir / f"global_model_round_{server_round}.pth"
            if src.exists():   # written by the server (plaintext) or hospital 1 (HE)
                shutil.copyfile(src, self.checkpoint_dir / C.BEST_MODEL_NAME)
        logger.info(f"Round {server_round}: global Dice {entry['dice_score']:.4f} "
                    f"(WT {entry['dice_wt']:.3f} TC {entry['dice_tc']:.3f} ET {entry['dice_et']:.3f})")
        done = server_round >= self.num_rounds
        self._export_metrics_json(status="completed" if done else "running")
        return entry["val_loss"], {"dice_score": entry["dice_score"]}

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _merge_clients(existing: List[dict], new: List[dict]) -> List[dict]:
        by_id = {int(c.get("client_id", i)): dict(c) for i, c in enumerate(existing)}
        for i, c in enumerate(new):
            cid = int(c.get("client_id", i))
            by_id.setdefault(cid, {"client_id": cid}).update(c)
        for cid, c in by_id.items():
            c["name"] = HOSPITAL_NAMES[cid] if cid < len(HOSPITAL_NAMES) else f"Hospital {cid + 1}"
        return [by_id[k] for k in sorted(by_id)]

    def _save_checkpoint(self, ndarrays, server_round: int) -> None:
        model = create_model()
        state = {k: torch.as_tensor(v) for k, v in zip(model.state_dict().keys(), ndarrays)}
        model.load_state_dict(state)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), self.checkpoint_dir / f"global_model_round_{server_round}.pth")

    def _export_metrics_json(self, status: str = "running") -> None:
        rounds = [self.rounds[k] for k in sorted(self.rounds)]
        data = {
            "project": C.PROJECT_NAME,
            "status": status,
            "num_rounds_planned": self.num_rounds,
            "num_rounds_completed": sum(1 for r in rounds if "dice_score" in r),
            "best_dice_score": self.best_dice_score,
            "best_round": self.best_round,
            "privacy": C.privacy_settings(),
            "elapsed_seconds": round(time.time() - self.started_at, 1),
            "rounds": rounds,
        }
        try:
            self.metrics_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.metrics_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2))
            tmp.replace(self.metrics_file)   # atomic: the dashboard never reads a half-written file
        except Exception as e:
            logger.error(f"Error writing metrics JSON: {e}")
