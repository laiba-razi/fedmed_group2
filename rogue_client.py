"""
FedMed - "rogue hospital" demo for mutual TLS.

This client trusts the FedMed CA (so it can verify the server) but has NO
hospital certificate. With mTLS on, the server rejects the TLS handshake
(PEER_DID_NOT_RETURN_A_CERTIFICATE) and this client never joins training.

    python -m backend.federated.server &      # terminal 1
    python rogue_client.py                    # terminal 2 -> connection refused
"""

import flwr as fl

from backend.federated.config import CERTS_DIR, SERVER_ADDRESS


class DummyClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        return []


if __name__ == "__main__":
    fl.client.start_client(
        server_address=SERVER_ADDRESS,
        client=DummyClient().to_client(),
        root_certificates=(CERTS_DIR / "ca.crt").read_bytes(),   # trusts the server, presents no cert
        max_retries=1,
    )
