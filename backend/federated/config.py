"""
FedMed - central configuration (3D brain-tumour segmentation, BraTS 2023 GLI).

Every value can be overridden with an environment variable, so the same code runs
the full experiment on a Kaggle/Colab GPU and a tiny smoke test on a laptop CPU.
"""

import os
from pathlib import Path


def _env(name, default):
    return os.getenv(name, default)


def _env_int(name, default):
    return int(os.getenv(name, default))


def _env_float(name, default):
    return float(os.getenv(name, default))


def _env_bool(name, default):
    return os.getenv(name, "1" if default else "0").lower() in ("1", "true", "yes", "on")


def _env_tuple(name, default):
    raw = os.getenv(name)
    return tuple(int(x) for x in raw.split(",")) if raw else default


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ============================================================
# Dataset
# ============================================================
# Folder holding one sub-folder per case: <case>/<case>-{t1c,t1n,t2f,t2w,seg}.nii.gz
DATASET_ROOT = Path(_env("FEDMED_DATASET_ROOT", str(PROJECT_ROOT / "datasets" / "BraTS2023")))
# Use only the first N cases (after a seeded shuffle). 0 = all 1,251 cases.
MAX_CASES = _env_int("FEDMED_MAX_CASES", 0)
MODALITIES = ["t1c", "t1n", "t2f", "t2w"]
# Fraction of cases held out as a TEST set: no hospital trains or selects models on them.
TEST_FRACTION = _env_float("FEDMED_TEST_FRACTION", 0.15)

# PUBLIC data: BraTS cases that belong to no hospital and are disjoint from the private
# cases above (incl. the test cases). Used only to pretrain a starting model; hospitals then
# fine-tune it (optionally with DP). Kept in a separate folder so the private split is unchanged.
PUBLIC_DATASET_ROOT = Path(_env("FEDMED_PUBLIC_ROOT", str(PROJECT_ROOT / "datasets" / "public")))
PUBLIC_CASES = _env_int("FEDMED_PUBLIC_CASES", 0)          # 0 = every case in PUBLIC_DATASET_ROOT

# BraTS 2023 GLI labels: 0 background, 1 NETC (necrotic core), 2 SNFH (edema), 3 ET (enhancing)
# Evaluation regions (BraTS standard): WT = 1+2+3, TC = 1+3, ET = 3
NUM_CLASSES = 4
REGIONS = ("WT", "TC", "ET")

# ============================================================
# Model / training
# ============================================================
IMAGE_SIZE = _env_tuple("FEDMED_PATCH", (128, 128, 128))   # training patch (and sliding-window ROI)
IN_CHANNELS = 4
OUT_CHANNELS = NUM_CLASSES
MODEL_CHANNELS = _env_tuple("FEDMED_CHANNELS", (16, 32, 64, 128, 256))
MODEL_STRIDES = _env_tuple("FEDMED_STRIDES", (2, 2, 2, 2))
NUM_RES_UNITS = _env_int("FEDMED_RES_UNITS", 2)

BATCH_SIZE = _env_int("FEDMED_BATCH", 1)
NUM_WORKERS = _env_int("FEDMED_WORKERS", 0)
CACHE_RATE = _env_float("FEDMED_CACHE_RATE", 0.1)
LEARNING_RATE = _env_float("FEDMED_LR", 1e-4)
# Federated starting point: "" = random init, else a state_dict (e.g. the public-pretrained model)
INIT_CHECKPOINT = _env("FEDMED_INIT_CHECKPOINT", "")
# Which parameters hospitals train: "all", or "head" = only the final output block
# (model.model[2]: 3,897 of 4.8 M params). Used for DP fine-tuning, where DP noise grows with
# the number of trainable parameters.
TRAINABLE = _env("FEDMED_TRAINABLE", "all")
NUM_EPOCHS = _env_int("FEDMED_EPOCHS", 5)          # centralized baseline epochs
SW_OVERLAP = _env_float("FEDMED_SW_OVERLAP", 0.25)  # sliding-window inference overlap
RANDOM_SEED = 42

_device = _env("FEDMED_DEVICE", "auto")
if _device == "auto":
    try:
        import torch
        _device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        _device = "cpu"
DEVICE = _device

# ============================================================
# Federated learning (Flower)
# ============================================================
SERVER_ADDRESS = _env("FEDMED_SERVER", "127.0.0.1:8080")
NUM_CLIENTS = _env_int("FEDMED_CLIENTS", 3)
NUM_ROUNDS = _env_int("FEDMED_ROUNDS", 5)
LOCAL_EPOCHS = _env_int("FEDMED_LOCAL_EPOCHS", 1)
MIN_AVAILABLE_CLIENTS = _env_int("FEDMED_MIN_AVAILABLE", NUM_CLIENTS)
MIN_FIT_CLIENTS = _env_int("FEDMED_MIN_FIT", min(2, NUM_CLIENTS))        # tolerate one hospital dropping out
MIN_EVALUATE_CLIENTS = _env_int("FEDMED_MIN_EVAL", min(2, NUM_CLIENTS))
# Encrypted updates are large (~hundreds of MB per client per round), so raise gRPC's limit.
GRPC_MAX_MESSAGE_LENGTH = _env_int("FEDMED_GRPC_MAX_BYTES", 2_000_000_000)

# ============================================================
# Privacy & security
# ============================================================
# Homomorphic encryption (TenSEAL CKKS) of client updates; server aggregates ciphertexts only.
HE_ENABLED = _env_bool("FEDMED_HE", False)
HE_POLY_MODULUS_DEGREE = _env_int("FEDMED_HE_POLY", 8192)     # -> 4096 slots per ciphertext
HE_COEFF_MOD_BIT_SIZES = list(_env_tuple("FEDMED_HE_COEFF", (60, 60)))   # 1 data prime + special prime: additions only
HE_GLOBAL_SCALE_BITS = _env_int("FEDMED_HE_SCALE_BITS", 40)
KEYS_DIR = Path(_env("FEDMED_KEYS_DIR", str(PROJECT_ROOT / "backend" / "privacy" / ".keys")))

# Differential privacy (Opacus DP-SGD on each client, RDP accountant)
DP_ENABLED = _env_bool("FEDMED_DP", False)
DP_TARGET_EPSILON = _env_float("FEDMED_DP_EPSILON", 3.2)
DP_TARGET_DELTA = _env_float("FEDMED_DP_DELTA", 1e-5)
DP_MAX_GRAD_NORM = _env_float("FEDMED_DP_MAX_GRAD_NORM", 1.0)

# Mutual TLS: server and every hospital present certificates signed by the FedMed CA.
MTLS_ENABLED = _env_bool("FEDMED_MTLS", True)
CERTS_DIR = Path(_env("FEDMED_CERTS_DIR", str(PROJECT_ROOT / "backend" / "privacy" / ".certs")))

# ============================================================
# Outputs
# ============================================================
CHECKPOINT_DIR = Path(_env("FEDMED_CHECKPOINT_DIR", str(PROJECT_ROOT / "checkpoints")))
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
BEST_MODEL_NAME = "best_model.pth"
BEST_MODEL_PATH = CHECKPOINT_DIR / BEST_MODEL_NAME
CENTRALIZED_MODEL_PATH = CHECKPOINT_DIR / "centralized_best.pth"
PUBLIC_PRETRAINED_PATH = CHECKPOINT_DIR / "public_pretrained.pth"

METRICS_DIR = Path(_env("FEDMED_LOGS_DIR", str(PROJECT_ROOT / "logs")))
METRICS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_FILE = Path(_env("FEDMED_METRICS_FILE", str(METRICS_DIR / "fl_metrics.json")))
CENTRALIZED_METRICS_FILE = METRICS_DIR / "centralized_metrics.json"
PUBLIC_PRETRAIN_METRICS_FILE = METRICS_DIR / "public_pretrain_metrics.json"

PROJECT_NAME = "FedMed"
VERSION = "2.0.0"


def privacy_settings() -> dict:
    """Snapshot of the privacy configuration, logged with every run."""
    return {
        "he_enabled": HE_ENABLED,
        "he_poly_modulus_degree": HE_POLY_MODULUS_DEGREE,
        "he_coeff_mod_bit_sizes": HE_COEFF_MOD_BIT_SIZES,
        "he_global_scale_bits": HE_GLOBAL_SCALE_BITS,
        "dp_enabled": DP_ENABLED,
        "dp_target_epsilon": DP_TARGET_EPSILON,
        "dp_target_delta": DP_TARGET_DELTA,
        "dp_max_grad_norm": DP_MAX_GRAD_NORM,
        "mtls_enabled": MTLS_ENABLED,
        "init_checkpoint": INIT_CHECKPOINT,
        "trainable": TRAINABLE,
    }
