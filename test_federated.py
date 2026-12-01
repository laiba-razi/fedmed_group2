"""
FedMed - test suite.

    python -m pytest test_federated.py -v        (or: python test_federated.py)

Covers partitioning, BraTS region Dice, plaintext FedAvg, CKKS encrypted
aggregation through the real Flower strategy (and that the server cannot
decrypt), and mutual TLS (a client without a CA-signed certificate is refused).
"""

import os
import socket
import subprocess
import tempfile
import unittest
from concurrent import futures
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="fedmed_test_"))
os.environ.update({
    "FEDMED_CHANNELS": "4,8", "FEDMED_STRIDES": "2", "FEDMED_RES_UNITS": "1", "FEDMED_PATCH": "16,16,16",
    "FEDMED_LOGS_DIR": str(_TMP / "logs"), "FEDMED_CHECKPOINT_DIR": str(_TMP / "ckpt"),
    "FEDMED_KEYS_DIR": str(_TMP / "keys"), "FEDMED_CERTS_DIR": str(_TMP / "certs"), "FEDMED_DEVICE": "cpu",
})

import grpc  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays  # noqa: E402

from backend.federated import config as C  # noqa: E402
from backend.federated.client import get_model_parameters, set_model_parameters  # noqa: E402
from backend.federated.dataset import partition_dataset  # noqa: E402
from backend.federated.metrics import region_dice  # noqa: E402
from backend.federated.model import create_model  # noqa: E402


class _Res:
    def __init__(self, arrays, n, **metrics):
        self.parameters = ndarrays_to_parameters(arrays)
        self.num_examples = n
        self.metrics = {"train_loss": 0.5, **metrics}


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestFedMed(unittest.TestCase):

    def test_partitioning_disjoint_and_complete(self):
        patients = [f"p{i:04d}" for i in range(100)]
        parts = [set(partition_dataset(patients, k, 3)) for k in range(3)]
        self.assertFalse(parts[0] & parts[1] or parts[1] & parts[2] or parts[0] & parts[2])
        self.assertEqual(set().union(*parts), set(patients))
        self.assertEqual(sorted(len(p) for p in parts), [33, 33, 34])

    def test_region_dice_brats_convention(self):
        true = torch.zeros(1, 1, 8, 8, 8, dtype=torch.long)
        true[0, 0, 2:6, 2:6, 2:6] = 2          # edema
        true[0, 0, 3:5, 3:5, 3:5] = 3          # enhancing
        d = region_dice(true, true)[0]
        self.assertTrue(torch.allclose(d, torch.ones(3)))          # perfect prediction
        empty = region_dice(torch.zeros_like(true), true)[0]
        self.assertEqual(empty.tolist(), [0.0, 0.0, 0.0])           # missed tumour scores 0, not inflated by background
        none = region_dice(torch.zeros_like(true), torch.zeros_like(true))[0]
        self.assertEqual(none.tolist(), [1.0, 1.0, 1.0])            # region absent in both -> 1

    def test_parameter_roundtrip(self):
        model = create_model()
        params = [p + 1.0 for p in get_model_parameters(model)]
        set_model_parameters(model, params)
        for a, b in zip(params, get_model_parameters(model)):
            np.testing.assert_allclose(a, b, atol=1e-6)

    def test_plaintext_fedavg_and_checkpoint(self):
        from backend.federated.strategy import FedMedStrategy
        strat = FedMedStrategy(he_enabled=False, metrics_file=_TMP / "logs" / "plain.json", min_fit_clients=2,
                               min_evaluate_clients=2, min_available_clients=2)
        base = get_model_parameters(create_model())
        a, b = [p * 0 + 1 for p in base], [p * 0 + 4 for p in base]
        agg, metrics = strat.aggregate_fit(1, [(None, _Res(a, 10)), (None, _Res(b, 30))], [])
        out = parameters_to_ndarrays(agg)
        np.testing.assert_allclose(out[0], np.full_like(base[0], 3.25))       # (1*10 + 4*30) / 40
        self.assertTrue((C.CHECKPOINT_DIR / "global_model_round_1.pth").exists())

    def test_ckks_aggregation_matches_fedavg_and_server_cannot_decrypt(self):
        from backend.federated import he
        from backend.federated.strategy import FedMedStrategy
        he.generate_keys(overwrite=True)
        client_ctx = he.load_client_context()
        strat = FedMedStrategy(he_enabled=True, metrics_file=_TMP / "logs" / "he.json", min_fit_clients=3,
                               min_evaluate_clients=3, min_available_clients=3)
        self.assertFalse(strat.he_ctx.has_secret_key())

        rng = np.random.default_rng(0)
        base = get_model_parameters(create_model())
        clients = [[(p + rng.normal(0, 0.1, p.shape)).astype(p.dtype) for p in base] for _ in range(3)]
        ns = [5, 10, 25]
        results = []
        for w, n in zip(clients, ns):
            payload, stats = he.encrypt_weighted(client_ctx, w, n)
            results.append((None, _Res(payload, n, **stats.as_metrics())))
        agg, _ = strat.aggregate_fit(1, results, [])
        cipher = parameters_to_ndarrays(agg)
        with self.assertRaises(Exception):           # public context only: decryption must fail
            he.try_decrypt(strat.he_ctx, cipher[0])

        decrypted = he.decrypt_average(client_ctx, cipher, sum(ns), base)
        expected = [sum(n * c[i].astype(np.float64) for c, n in zip(clients, ns)) / sum(ns) for i in range(len(base))]
        for d, e in zip(decrypted, expected):
            np.testing.assert_allclose(d, e, atol=1e-5)
        self.assertEqual(strat.params_format, "ckks")
        self.assertEqual(strat.weight_total, float(sum(ns)))
        # TenSEAL must only ever load in the isolated helper process (he_worker.py), never here,
        # because its bundled protobuf can clash with native libraries the ML stack loads.
        import sys
        self.assertNotIn("tenseal", sys.modules)


class TestMutualTLS(unittest.TestCase):
    """A gRPC server configured like the Flower server (via mtls.enforce_client_auth)."""

    @classmethod
    def setUpClass(cls):
        script = Path(__file__).parent / "backend" / "privacy" / "generate_certs.sh"
        certs = Path(os.environ["FEDMED_CERTS_DIR"])
        # FEDMED_CERTS_DIR points the script at a temp folder, leaving the real .certs untouched
        subprocess.run(["bash", str(script), "1"], check=True, capture_output=True, env=dict(os.environ))
        # an attacker's certificate signed by a DIFFERENT CA
        rogue = _TMP / "rogue"
        rogue.mkdir(exist_ok=True)
        subprocess.run(["openssl", "req", "-x509", "-nodes", "-newkey", "rsa:2048", "-days", "1",
                        "-keyout", str(rogue / "r.key"), "-out", str(rogue / "r.pem"), "-subj", "/CN=rogue"],
                       check=True, capture_output=True)
        cls.rogue = rogue

        from backend.federated import mtls
        cls.mtls = mtls
        original = grpc.ssl_server_credentials
        mtls.enforce_client_auth()
        ca, cert, key = mtls.server_certificates(certs)
        creds = grpc.ssl_server_credentials(((key, cert),), root_certificates=ca)   # Flower's call (no client auth)
        grpc.ssl_server_credentials = original
        cls.port = _free_port()
        cls.server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        cls.server.add_secure_port(f"127.0.0.1:{cls.port}", creds)
        cls.server.start()
        cls.ca = ca

    @classmethod
    def tearDownClass(cls):
        cls.server.stop(None)

    def _connects(self, **creds) -> bool:
        channel = grpc.secure_channel(f"localhost:{self.port}", grpc.ssl_channel_credentials(self.ca, **creds))
        try:
            grpc.channel_ready_future(channel).result(timeout=3)
            return True
        except grpc.FutureTimeoutError:
            return False
        finally:
            channel.close()

    def test_hospital_with_ca_signed_cert_connects(self):
        _, key, cert = self.mtls.client_credentials(0, os.environ["FEDMED_CERTS_DIR"])
        self.assertTrue(self._connects(private_key=key, certificate_chain=cert))

    def test_client_without_certificate_is_refused(self):
        self.assertFalse(self._connects())

    def test_client_with_foreign_ca_certificate_is_refused(self):
        self.assertFalse(self._connects(private_key=(self.rogue / "r.key").read_bytes(),
                                        certificate_chain=(self.rogue / "r.pem").read_bytes()))

    def test_plaintext_client_is_refused(self):
        channel = grpc.insecure_channel(f"localhost:{self.port}")
        with self.assertRaises(grpc.FutureTimeoutError):
            grpc.channel_ready_future(channel).result(timeout=3)
        channel.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
