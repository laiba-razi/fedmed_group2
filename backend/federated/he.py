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
ciphertext + ciphertext (no multiplication, so no rescaling), and one 60-bit data
prime plus the 60-bit special prime is enough: moduli [60, 60] = 120 bits, well
under the 218-bit limit for 128-bit security at N = 8192. That makes each
ciphertext half the size of a [60, 40, 60] chain at the same accuracy (~1e-8):
about 154 MB per hospital per round for the 4.8 M-parameter U-Net.

Process isolation: TenSEAL is never imported in the training/server process. All
CKKS operations run in a helper interpreter that loads only TenSEAL + NumPy
(he_worker.py), because TenSEAL's bundled protobuf can clash with native
libraries the ML stack loads (seen on Kaggle as "ValueError: failed to save proto").
A "context" here is a handle (the path of the serialized context file); the
secret key itself only ever lives in hospital-side files and helper processes.
"""

from __future__ import annotations

import atexit
import importlib.util
import os
import pickle
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

from backend.federated import config as C

TENSEAL_AVAILABLE = importlib.util.find_spec("tenseal") is not None
SECRET_CONTEXT_FILE = "ckks_secret.context"   # hospitals only
PUBLIC_CONTEXT_FILE = "ckks_public.context"   # server


def _require_tenseal():
    if not TENSEAL_AVAILABLE:
        raise RuntimeError("TenSEAL is not installed: `pip install tenseal` (wheels for Python 3.10-3.13).")


# ------------------------------------------------------------------ helper process
class _HEWorker:
    """One long-lived TenSEAL helper per process, spoken to over stdin/stdout pipes."""

    def __init__(self):
        _require_tenseal()
        env = dict(os.environ)
        env["PYTHONPATH"] = str(C.PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(
            [sys.executable, "-c", "from backend.federated.he_worker import serve; serve()"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=str(C.PROJECT_ROOT), env=env,
        )
        self.lock = threading.Lock()

    def call(self, op: str, *args):
        blob = pickle.dumps((op, args), protocol=pickle.HIGHEST_PROTOCOL)
        with self.lock:
            try:
                self.proc.stdin.write(struct.pack("<Q", len(blob)))
                self.proc.stdin.write(blob)
                self.proc.stdin.flush()
                header = self.proc.stdout.read(8)
                if len(header) < 8:
                    raise EOFError
                body = self.proc.stdout.read(struct.unpack("<Q", header)[0])
            except (BrokenPipeError, EOFError):
                raise RuntimeError(f"TenSEAL helper process exited (code {self.proc.poll()}); see its stderr above.")
        status, result = pickle.loads(body)
        if status != "ok":
            raise RuntimeError(f"TenSEAL {op} failed: {result}")
        return result

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


_worker = None
_worker_lock = threading.Lock()


def _call(op: str, *args):
    global _worker
    with _worker_lock:
        if _worker is None or _worker.proc.poll() is not None:
            _worker = _HEWorker()
            atexit.register(_worker.close)
    return _worker.call(op, *args)


def peak_rss_mb(pid=None) -> float:
    """Peak resident memory (VmHWM) of a process in MB; this process if pid is None."""
    try:
        for line in open(f"/proc/{pid or 'self'}/status"):
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return 0.0


def helper_peak_rss_mb() -> float:
    """Peak memory of this process's TenSEAL helper (0 if it was never started)."""
    return peak_rss_mb(_worker.proc.pid) if _worker is not None and _worker.proc.poll() is None else 0.0


# ------------------------------------------------------------------ keys
@dataclass(frozen=True)
class CKKSContext:
    """Handle to a serialized CKKS context file (secret = hospital side, public = server side)."""
    path: str

    def has_secret_key(self) -> bool:
        return bool(_call("has_secret_key", self.path))


def generate_keys(keys_dir: Path = C.KEYS_DIR, overwrite: bool = False) -> Tuple[Path, Path]:
    """Key dealer: write the secret context (hospitals) and the public context (server)."""
    keys_dir = Path(keys_dir)
    keys_dir.mkdir(parents=True, exist_ok=True)
    secret_path, public_path = keys_dir / SECRET_CONTEXT_FILE, keys_dir / PUBLIC_CONTEXT_FILE
    if secret_path.exists() and public_path.exists() and not overwrite:
        return secret_path, public_path
    _call("generate_keys", str(secret_path), str(public_path), C.HE_POLY_MODULUS_DEGREE,
          list(C.HE_COEFF_MOD_BIT_SIZES), C.HE_GLOBAL_SCALE_BITS)
    return secret_path, public_path


def load_context(path: Path) -> CKKSContext:
    _require_tenseal()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CKKS context not found: {path} (run generate_keys first)")
    return CKKSContext(str(path))


def load_client_context(keys_dir: Path = C.KEYS_DIR) -> CKKSContext:
    return load_context(Path(keys_dir) / SECRET_CONTEXT_FILE)


def load_server_context(keys_dir: Path = C.KEYS_DIR) -> CKKSContext:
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


def _slots() -> int:
    """CKKS packs poly_modulus_degree / 2 real values into one ciphertext."""
    return C.HE_POLY_MODULUS_DEGREE // 2


# ------------------------------------------------------------------ bulk data via files
def _tmpdir():
    """Scratch space for ciphertext files (FEDMED_HE_TMP, else the system temp dir)."""
    import tempfile
    return tempfile.TemporaryDirectory(prefix="fedmed_he_", dir=os.environ.get("FEDMED_HE_TMP") or None)


def _write_payload(path: str, parts) -> None:
    """Write ciphertext arrays as length-prefixed records without copying them."""
    with open(path, "wb") as f:
        for part in parts:
            buf = memoryview(np.ascontiguousarray(part, dtype=np.uint8)) if isinstance(part, np.ndarray) else memoryview(part)
            f.write(struct.pack("<Q", buf.nbytes))
            f.write(buf)


def _read_payload(path: str) -> List[np.ndarray]:
    out = []
    with open(path, "rb") as f:
        while True:
            header = f.read(8)
            if not header:
                return out
            out.append(np.frombuffer(f.read(struct.unpack("<Q", header)[0]), dtype=np.uint8))


def encrypt_weighted(ctx: CKKSContext, arrays: Sequence[np.ndarray], weight: float) -> Tuple[List[np.ndarray], EncryptionStats]:
    """Return Enc(weight * w) as a list of uint8 arrays (one serialized ciphertext each)."""
    t0 = time.time()
    flat = flatten(arrays) * float(weight)
    with _tmpdir() as d:
        values, out = os.path.join(d, "values.npy"), os.path.join(d, "enc.bin")
        np.save(values, flat)
        _call("encrypt", ctx.path, values, out, _slots())
        payload = _read_payload(out)
    stats = EncryptionStats(
        num_values=int(flat.size),
        num_ciphertexts=len(payload),
        ciphertext_bytes=int(sum(p.nbytes for p in payload)),
        plaintext_bytes=int(sum(np.asarray(a).astype(np.float32).nbytes for a in arrays)),
        seconds=time.time() - t0,
    )
    return payload, stats


def aggregate_ciphertexts(public_ctx: CKKSContext, client_payloads) -> Tuple[List[np.ndarray], float]:
    """Server side: slot-wise homomorphic sum of every client's ciphertexts (no decryption).

    `client_payloads` may be a generator: each client's payload is written to disk and
    released before the next one is materialized, so peak memory stays ~one update.
    """
    t0 = time.time()
    with _tmpdir() as d:
        paths = []
        for i, payload in enumerate(client_payloads):
            path = os.path.join(d, f"client{i}.bin")
            _write_payload(path, payload)
            paths.append(path)
            del payload
        out = os.path.join(d, "sum.bin")
        _call("aggregate", public_ctx.path, paths, out)
        summed = _read_payload(out)
    return summed, time.time() - t0


def decrypt_average(ctx: CKKSContext, payload: Sequence[np.ndarray], total_weight: float,
                    templates: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Hospital side: decrypt Σ n_k w_k and divide by N = Σ n_k."""
    if total_weight <= 0:
        raise ValueError("total_weight must be positive")
    n_values = int(sum(np.prod(t.shape) for t in templates))
    with _tmpdir() as d:
        enc, out = os.path.join(d, "enc.bin"), os.path.join(d, "values.npy")
        _write_payload(enc, payload)
        _call("decrypt", ctx.path, enc, n_values, out)
        flat = np.load(out) / float(total_weight)
    return unflatten(flat, templates)


def try_decrypt(ctx: CKKSContext, part: np.ndarray) -> np.ndarray:
    """Decrypt one ciphertext with `ctx`. Raises if the context holds no secret key."""
    with _tmpdir() as d:
        enc, out = os.path.join(d, "enc.bin"), os.path.join(d, "values.npy")
        _write_payload(enc, [part])
        _call("decrypt", ctx.path, enc, 1, out)
        return np.load(out)


def encrypt_sample(ctx: CKKSContext, values: Sequence[float]) -> bytes:
    """Encrypt a few values (for showing a real ciphertext in the audit page)."""
    with _tmpdir() as d:
        src, out = os.path.join(d, "values.npy"), os.path.join(d, "enc.bin")
        np.save(src, np.asarray(values, dtype=np.float64))
        _call("encrypt", ctx.path, src, out, _slots())
        return _read_payload(out)[0].tobytes()
