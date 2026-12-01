"""
FedMed - Homomorphic encryption of model updates (TenSEAL, CKKS scheme).

Protocol (one round):

  key dealer (once) : generates a CKKS context. Hospitals receive the full context
                      (public + secret key). The server receives only the PUBLIC
                      context, so it can add ciphertexts but can never decrypt.
  hospital k        : flattens its model weights w_k, multiplies by its sample count
                      n_k, packs 4,096 values per ciphertext and encrypts: Enc(n_k * w_k).
  server            : adds the ciphertexts slot-wise:  Σ_k Enc(n_k * w_k) = Enc(Σ_k n_k * w_k).
                      It sees ciphertext only, plus each hospital's sample count n_k.
  hospital (next)   : decrypts the sum and divides by N = Σ_k n_k -> FedAvg weights.

Because the weighting by n_k happens before encryption, the server only needs
ciphertext + ciphertext (no multiplication), so a small modulus chain is enough
([60, 40, 60] bits, 128-bit security at N = 8192).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

try:
    import tenseal as ts
    TENSEAL_AVAILABLE = True
except ImportError:  # pragma: no cover
    ts = None
    TENSEAL_AVAILABLE = False

from backend.federated import config as C

SECRET_CONTEXT_FILE = "ckks_secret.context"   # hospitals only
PUBLIC_CONTEXT_FILE = "ckks_public.context"   # server


def _require_tenseal():
    if not TENSEAL_AVAILABLE:
        raise RuntimeError("TenSEAL is not installed: `pip install tenseal` (wheels for Python 3.10-3.13).")


# ------------------------------------------------------------------ keys
def create_context(
    poly_modulus_degree: int = C.HE_POLY_MODULUS_DEGREE,
    coeff_mod_bit_sizes: Sequence[int] = tuple(C.HE_COEFF_MOD_BIT_SIZES),
    scale_bits: int = C.HE_GLOBAL_SCALE_BITS,
):
    _require_tenseal()
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=poly_modulus_degree,
                     coeff_mod_bit_sizes=list(coeff_mod_bit_sizes))
    ctx.global_scale = 2 ** scale_bits
    return ctx


def generate_keys(keys_dir: Path = C.KEYS_DIR, overwrite: bool = False) -> Tuple[Path, Path]:
    """Key dealer: write the secret context (hospitals) and the public context (server)."""
    keys_dir = Path(keys_dir)
    keys_dir.mkdir(parents=True, exist_ok=True)
    secret_path, public_path = keys_dir / SECRET_CONTEXT_FILE, keys_dir / PUBLIC_CONTEXT_FILE
    if secret_path.exists() and public_path.exists() and not overwrite:
        return secret_path, public_path
    ctx = create_context()
    secret_path.write_bytes(ctx.serialize(save_secret_key=True))
    ctx.make_context_public()                      # drops the secret key
    public_path.write_bytes(ctx.serialize())
    return secret_path, public_path


def load_context(path: Path):
    _require_tenseal()
    return ts.context_from(Path(path).read_bytes())


def load_client_context(keys_dir: Path = C.KEYS_DIR):
    return load_context(Path(keys_dir) / SECRET_CONTEXT_FILE)


def load_server_context(keys_dir: Path = C.KEYS_DIR):
    ctx = load_context(Path(keys_dir) / PUBLIC_CONTEXT_FILE)
    if ctx.has_secret_key():
        raise RuntimeError("Server context must not contain the CKKS secret key.")
    return ctx


# ------------------------------------------------------------------ packing
@dataclass
class EncryptionStats:
    num_values: int
    num_ciphertexts: int
    ciphertext_bytes: int
    plaintext_bytes: int
    seconds: float

    def as_metrics(self, prefix: str = "he_") -> dict:
        return {
            f"{prefix}num_ciphertexts": self.num_ciphertexts,
            f"{prefix}ciphertext_mb": round(self.ciphertext_bytes / 1e6, 3),
            f"{prefix}plaintext_mb": round(self.plaintext_bytes / 1e6, 3),
            f"{prefix}expansion": round(self.ciphertext_bytes / max(self.plaintext_bytes, 1), 2),
            f"{prefix}seconds": round(self.seconds, 3),
        }


def flatten(arrays: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrays])


def unflatten(flat: np.ndarray, templates: Sequence[np.ndarray]) -> List[np.ndarray]:
    out, offset = [], 0
    for t in templates:
        n = int(np.prod(t.shape))
        chunk = flat[offset:offset + n].reshape(t.shape)
        if np.issubdtype(t.dtype, np.integer):
            chunk = np.rint(chunk)
        out.append(chunk.astype(t.dtype))
        offset += n
    if offset != flat.size:
        raise ValueError(f"Decrypted {flat.size} values but the model has {offset}.")
    return out


def _slots(ctx) -> int:
    """CKKS packs poly_modulus_degree / 2 real values into one ciphertext."""
    return C.HE_POLY_MODULUS_DEGREE // 2


def encrypt_weighted(ctx, arrays: Sequence[np.ndarray], weight: float) -> Tuple[List[np.ndarray], EncryptionStats]:
    """Return Enc(weight * w) as a list of uint8 arrays (one serialized ciphertext each)."""
    t0 = time.time()
    flat = flatten(arrays) * float(weight)
    slots = _slots(ctx)
    payload = []
    for start in range(0, flat.size, slots):
        vec = ts.ckks_vector(ctx, flat[start:start + slots].tolist())
        payload.append(np.frombuffer(vec.serialize(), dtype=np.uint8))
    stats = EncryptionStats(
        num_values=int(flat.size),
        num_ciphertexts=len(payload),
        ciphertext_bytes=int(sum(p.nbytes for p in payload)),
        plaintext_bytes=int(sum(np.asarray(a).astype(np.float32).nbytes for a in arrays)),
        seconds=time.time() - t0,
    )
    return payload, stats


def aggregate_ciphertexts(public_ctx, client_payloads: Sequence[Sequence[np.ndarray]]) -> Tuple[List[np.ndarray], float]:
    """Server side: slot-wise homomorphic sum of every client's ciphertexts (no decryption)."""
    t0 = time.time()
    lengths = {len(p) for p in client_payloads}
    if len(lengths) != 1:
        raise ValueError(f"Clients sent different numbers of ciphertexts: {sorted(lengths)}")
    summed = []
    for parts in zip(*client_payloads):
        acc = ts.ckks_vector_from(public_ctx, parts[0].tobytes())
        for part in parts[1:]:
            acc += ts.ckks_vector_from(public_ctx, part.tobytes())
        summed.append(np.frombuffer(acc.serialize(), dtype=np.uint8))
    return summed, time.time() - t0


def decrypt_average(ctx, payload: Sequence[np.ndarray], total_weight: float,
                    templates: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Hospital side: decrypt Σ n_k w_k and divide by N = Σ n_k."""
    if total_weight <= 0:
        raise ValueError("total_weight must be positive")
    n_values = int(sum(np.prod(t.shape) for t in templates))
    values = []
    for part in payload:
        values.extend(ts.ckks_vector_from(ctx, part.tobytes()).decrypt())
    flat = np.asarray(values[:n_values], dtype=np.float64) / float(total_weight)
    return unflatten(flat, templates)
