"""
FedMed - mutual TLS for the Flower gRPC channel.

Plain TLS (what Flower's legacy `start_server(certificates=...)` gives you) only
authenticates the SERVER: Flower calls `grpc.ssl_server_credentials(...,
require_client_auth=False)`, so any client that trusts the CA can join.

Mutual TLS also authenticates every HOSPITAL: each one holds a key + certificate
signed by the FedMed CA, and the server rejects the TLS handshake of any client
that cannot present one.

Flower's legacy API exposes neither switch, so this module wraps the two gRPC
credential factories it uses, in the process that calls them:
  * server process : `grpc.ssl_server_credentials`  -> require_client_auth=True
  * client process : `grpc.ssl_channel_credentials` -> adds the hospital's key + cert
"""

import functools
import logging
from pathlib import Path
from typing import Tuple

import grpc

from backend.federated.config import CERTS_DIR

logger = logging.getLogger("FedMedMTLS")


def server_certificates(certs_dir: Path = CERTS_DIR) -> Tuple[bytes, bytes, bytes]:
    """(CA cert, server cert, server key) in the order Flower's start_server expects."""
    d = Path(certs_dir)
    return (d / "ca.crt").read_bytes(), (d / "server.pem").read_bytes(), (d / "server.key").read_bytes()


def client_credentials(client_id: int, certs_dir: Path = CERTS_DIR) -> Tuple[bytes, bytes, bytes]:
    """(CA cert, hospital key, hospital cert)."""
    d = Path(certs_dir)
    name = f"hospital{client_id + 1}"
    return (d / "ca.crt").read_bytes(), (d / f"{name}.key").read_bytes(), (d / f"{name}.pem").read_bytes()


def enforce_client_auth() -> None:
    """Server process: every TLS handshake must present a CA-signed client certificate."""
    original = getattr(grpc.ssl_server_credentials, "__wrapped__", grpc.ssl_server_credentials)

    @functools.wraps(original)
    def ssl_server_credentials(private_key_certificate_chain_pairs, root_certificates=None,
                               require_client_auth=False):
        if root_certificates is None:
            raise ValueError("mTLS needs the CA certificate to verify hospital certificates.")
        return original(private_key_certificate_chain_pairs, root_certificates=root_certificates,
                        require_client_auth=True)

    grpc.ssl_server_credentials = ssl_server_credentials
    logger.info("mTLS enabled: server requires CA-signed client certificates.")


def present_client_certificate(private_key: bytes, certificate_chain: bytes) -> None:
    """Client process: attach this hospital's key + certificate to every secure channel."""
    original = getattr(grpc.ssl_channel_credentials, "__wrapped__", grpc.ssl_channel_credentials)

    @functools.wraps(original)
    def ssl_channel_credentials(root_certificates=None, private_key=None, certificate_chain=None):
        return original(root_certificates=root_certificates,
                        private_key=private_key_bytes, certificate_chain=certificate_chain_bytes)

    private_key_bytes, certificate_chain_bytes = private_key, certificate_chain
    grpc.ssl_channel_credentials = ssl_channel_credentials
    logger.info("mTLS enabled: client presents its hospital certificate.")
