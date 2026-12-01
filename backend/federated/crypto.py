"""
FedMed - privacy & security telemetry for the audit dashboard.

Everything here is read from real artefacts of the last run: the round log
(logs/fl_metrics.json: DP epsilon per round, ciphertext sizes and timings), the
CKKS key files, and the X.509 certificates. Nothing is hard-coded.

The cryptography itself lives in:
  backend/federated/he.py    TenSEAL CKKS encryption + ciphertext aggregation
  backend/federated/client.py Opacus DP-SGD (per-sample clipping + noise + RDP accountant)
  backend/federated/mtls.py  mutual TLS on the Flower gRPC channel
"""

import json
from pathlib import Path
from typing import Optional

from backend.federated import config as C


def _load_metrics(metrics_file: Path = C.METRICS_FILE) -> dict:
    try:
        return json.loads(Path(metrics_file).read_text())
    except Exception:
        return {}


def _cert_info(path: Path) -> Optional[dict]:
    try:
        from cryptography import x509
        cert = x509.load_pem_x509_certificate(path.read_bytes())
        return {
            "subject": cert.subject.rfc4514_string(),
            "issuer": cert.issuer.rfc4514_string(),
            "not_after": cert.not_valid_after_utc.date().isoformat(),
            "serial": format(cert.serial_number, "x")[:16],
        }
    except Exception:
        return None


def _sample_ciphertext(n_values: int = 8) -> Optional[dict]:
    """Encrypt the first weights of the best global model to show a REAL ciphertext."""
    try:
        import numpy as np
        import torch
        from backend.federated import he
        secret = C.KEYS_DIR / he.SECRET_CONTEXT_FILE
        if not (secret.exists() and C.BEST_MODEL_PATH.exists()):
            return None
        ctx = he.load_context(secret)
        state = torch.load(C.BEST_MODEL_PATH, map_location="cpu")
        first = next(iter(state.values())).flatten()[:n_values].double().numpy()
        blob = he.encrypt_sample(ctx, first.tolist())
        return {"plaintext": [round(float(x), 4) for x in first],
                "ciphertext_hex": [blob[i:i + 32].hex() for i in range(64, 64 + 4 * 32, 32)],
                "ciphertext_bytes": len(blob)}
    except Exception:
        return None


def get_privacy_telemetry(metrics_file: Path = C.METRICS_FILE) -> dict:
    data = _load_metrics(metrics_file)
    rounds = data.get("rounds", [])
    settings = data.get("privacy") or C.privacy_settings()
    last = rounds[-1] if rounds else {}
    clients = last.get("clients", [])

    eps_curve = [{"round": r["round"], "epsilon": r["dp_epsilon"]} for r in rounds if "dp_epsilon" in r]
    noise = next((c.get("dp_noise_multiplier") for c in clients if c.get("dp_noise_multiplier")), None)
    he_mb = last.get("he_ciphertext_mb_per_client")
    plain_mb = next((c.get("he_plaintext_mb") for c in clients if c.get("he_plaintext_mb")), None)

    certs_dir = C.CERTS_DIR
    hospital_certs = sorted(certs_dir.glob("hospital*.pem")) if certs_dir.exists() else []

    logs = []
    if rounds:
        logs.append(f"[RUN] {data.get('status', 'unknown')}: {data.get('num_rounds_completed', 0)}/"
                    f"{data.get('num_rounds_planned', '?')} rounds, best Dice {data.get('best_dice_score', 0):.4f}")
    if settings.get("mtls_enabled"):
        logs.append(f"[mTLS] Server required CA-signed client certificates; {len(hospital_certs)} hospital certs issued")
    else:
        logs.append("[TLS] Server-authenticated TLS only (mTLS disabled for this run)")
    for r in rounds:
        if r.get("aggregation") == "ckks_ciphertext_sum":
            logs.append(f"[HE] Round {r['round']}: server summed {r.get('he_num_ciphertexts')} CKKS ciphertexts/hospital "
                        f"({r.get('he_ciphertext_mb_per_client')} MB each) in {r.get('he_server_seconds')}s without the secret key")
        elif r.get("aggregation"):
            logs.append(f"[AGG] Round {r['round']}: plaintext FedAvg over {r.get('active_clients')} hospitals")
        if "dp_epsilon" in r:
            logs.append(f"[DP] Round {r['round']}: privacy spent epsilon={r['dp_epsilon']:.3f} "
                        f"(delta={settings.get('dp_target_delta')}) on the worst-case hospital")

    return {
        "has_run": bool(rounds),
        "run_status": data.get("status"),
        "tenseal_available": _tenseal_available(),
        "scheme": "TenSEAL CKKS Homomorphic Encryption",
        "he_enabled": settings.get("he_enabled", False),
        "poly_modulus_degree": settings.get("he_poly_modulus_degree", C.HE_POLY_MODULUS_DEGREE),
        "coeff_mod_bit_sizes": settings.get("he_coeff_mod_bit_sizes", C.HE_COEFF_MOD_BIT_SIZES),
        "global_scale": f"2^{settings.get('he_global_scale_bits', C.HE_GLOBAL_SCALE_BITS)}",
        "ciphertext_size_mb": he_mb,
        "plaintext_size_mb": plain_mb,
        "ciphertext_expansion": round(he_mb / plain_mb, 1) if he_mb and plain_mb else None,
        "num_ciphertexts": last.get("he_num_ciphertexts"),
        "sample_ciphertext": _sample_ciphertext() if settings.get("he_enabled") else None,
        "differential_privacy": {
            "enabled": settings.get("dp_enabled", False),
            "mechanism": "DP-SGD (Opacus): per-sample clipping + Gaussian noise, RDP accountant",
            "target_epsilon": settings.get("dp_target_epsilon"),
            "epsilon_spent": eps_curve[-1]["epsilon"] if eps_curve else None,
            "epsilon_curve": eps_curve,
            "delta": settings.get("dp_target_delta"),
            "noise_multiplier": noise,
            "max_grad_norm": settings.get("dp_max_grad_norm"),
        },
        "transport": {
            "mtls_enabled": settings.get("mtls_enabled", False),
            "ca": _cert_info(certs_dir / "ca.crt"),
            "server": _cert_info(certs_dir / "server.pem"),
            "hospitals": [i for i in (_cert_info(p) for p in hospital_certs) if i],
        },
        "audit_logs": logs,
    }


def _tenseal_available() -> bool:
    # Never import TenSEAL in this process (see he.py): just check it is installed.
    import importlib.util
    return importlib.util.find_spec("tenseal") is not None
