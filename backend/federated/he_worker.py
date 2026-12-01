"""
FedMed - isolated TenSEAL process.

TenSEAL ships its own compiled protobuf. In a process that has already loaded the
full ML stack (PyTorch + MONAI + their native dependencies), some environments
(Kaggle's image, for one) end up with a conflicting protobuf and TenSEAL fails
with "failed to save proto". So every TenSEAL operation runs HERE, in a separate
interpreter that imports nothing but TenSEAL and NumPy, and the training/server
processes talk to it over a pipe (backend/federated/he.py does the talking).

Wire format: 8-byte little-endian length + pickle, in both directions.
Request:  (op_name, args_tuple)       Response: ("ok", result) or ("err", message)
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


def op_encrypt(path, flat, slots):
    ctx = _ctx(path)
    flat = np.asarray(flat, dtype=np.float64)
    return [ts.ckks_vector(ctx, flat[i:i + slots].tolist()).serialize() for i in range(0, flat.size, slots)]


def op_aggregate(path, client_payloads):
    ctx = _ctx(path)
    lengths = {len(p) for p in client_payloads}
    if len(lengths) != 1:
        raise ValueError(f"Clients sent different numbers of ciphertexts: {sorted(lengths)}")
    out = []
    for parts in zip(*client_payloads):
        acc = ts.ckks_vector_from(ctx, parts[0])
        for part in parts[1:]:
            acc += ts.ckks_vector_from(ctx, part)
        out.append(acc.serialize())
    return out


def op_decrypt(path, parts, n_values):
    ctx = _ctx(path)
    values = []
    for part in parts:
        values.extend(ts.ckks_vector_from(ctx, part).decrypt())
    return np.asarray(values[:n_values], dtype=np.float64)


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
