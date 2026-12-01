"""
FedMed - isolated TenSEAL process.

TenSEAL ships its own compiled protobuf. In a process that has already loaded the
full ML stack (PyTorch + MONAI + their native dependencies), some environments
(Kaggle's image, for one) end up with a conflicting protobuf and TenSEAL fails
with "failed to save proto". So every TenSEAL operation runs HERE, in a separate
interpreter that imports nothing but TenSEAL and NumPy, and the training/server
processes talk to it over a pipe (backend/federated/he.py does the talking).

Control messages go over the pipe (8-byte little-endian length + pickle). Bulk
data never does: ciphertexts are streamed through files, one ciphertext at a
time, so neither process ever holds a whole update (or three of them) twice in
memory. A ciphertext file is a sequence of records: 8-byte length + bytes.
"""

import pickle
import struct
import sys

import numpy as np
import tenseal as ts

_contexts = {}


def _ctx(path):
    if path not in _contexts:
        with open(path, "rb") as f:
            _contexts[path] = ts.context_from(f.read())
    return _contexts[path]


def read_records(f):
    """Yield the byte records of an open ciphertext file, one at a time."""
    while True:
        header = f.read(8)
        if not header:
            return
        if len(header) < 8:
            raise ValueError("truncated ciphertext file")
        yield f.read(struct.unpack("<Q", header)[0])


def write_record(f, blob):
    f.write(struct.pack("<Q", len(blob)))
    f.write(blob)


def op_generate_keys(secret_path, public_path, poly_modulus_degree, coeff_mod_bit_sizes, scale_bits):
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=poly_modulus_degree,
                     coeff_mod_bit_sizes=list(coeff_mod_bit_sizes))
    ctx.global_scale = 2 ** scale_bits
    with open(secret_path, "wb") as f:
        f.write(ctx.serialize(save_secret_key=True))
    ctx.make_context_public()                     # drops the secret key
    with open(public_path, "wb") as f:
        f.write(ctx.serialize())
    _contexts.pop(secret_path, None)
    _contexts.pop(public_path, None)
    return True


def op_has_secret_key(path):
    return bool(_ctx(path).has_secret_key())


def op_encrypt(ctx_path, values_npy, out_path, slots):
    """Encrypt a float64 .npy vector into out_path, `slots` values per ciphertext."""
    ctx = _ctx(ctx_path)
    flat = np.load(values_npy, mmap_mode="r")
    count = 0
    with open(out_path, "wb") as out:
        for i in range(0, flat.shape[0], slots):
            write_record(out, ts.ckks_vector(ctx, np.asarray(flat[i:i + slots], dtype=np.float64).tolist()).serialize())
            count += 1
    return count


def op_aggregate(ctx_path, in_paths, out_path):
    """Slot-wise sum of several ciphertext files, streamed one ciphertext per client at a time."""
    ctx = _ctx(ctx_path)
    files = [open(p, "rb") for p in in_paths]
    count = 0
    try:
        streams = [read_records(f) for f in files]
        with open(out_path, "wb") as out:
            while True:
                parts = [next(s, None) for s in streams]
                if all(p is None for p in parts):
                    break
                if any(p is None for p in parts):
                    raise ValueError("clients sent different numbers of ciphertexts")
                acc = ts.ckks_vector_from(ctx, parts[0])
                for part in parts[1:]:
                    acc += ts.ckks_vector_from(ctx, part)
                write_record(out, acc.serialize())
                count += 1
    finally:
        for f in files:
            f.close()
    return count


def op_decrypt(ctx_path, in_path, n_values, out_npy):
    """Decrypt a ciphertext file into a float64 .npy vector of the first n_values slots."""
    ctx = _ctx(ctx_path)
    out = np.empty(n_values, dtype=np.float64)
    filled = 0
    with open(in_path, "rb") as f:
        for blob in read_records(f):
            if filled >= n_values:
                break
            vals = ts.ckks_vector_from(ctx, blob).decrypt()
            take = min(len(vals), n_values - filled)
            out[filled:filled + take] = vals[:take]
            filled += take
    if filled < n_values:
        raise ValueError(f"ciphertexts hold {filled} values, expected {n_values}")
    np.save(out_npy, out)
    return filled


OPS = {name[3:]: fn for name, fn in globals().items() if name.startswith("op_")}


def _read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def serve():
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr                       # stray prints must not corrupt the pipe
    while True:
        header = _read_exact(inp, 8)
        if header is None:
            return
        request = _read_exact(inp, struct.unpack("<Q", header)[0])
        if request is None:
            return
        name, args = pickle.loads(request)
        try:
            response = ("ok", OPS[name](*args))
        except Exception as e:                    # report, keep serving
            response = ("err", f"{type(e).__name__}: {e}")
        blob = pickle.dumps(response, protocol=pickle.HIGHEST_PROTOCOL)
        out.write(struct.pack("<Q", len(blob)))
        out.write(blob)
        out.flush()


if __name__ == "__main__":
    serve()
