"""
FedMed - central Flower server (gRPC over mutual TLS).
"""

import argparse
import logging

from flwr.server import ServerConfig, start_server

from backend.federated import config as C
from backend.federated import mtls
from backend.federated.strategy import FedMedStrategy

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FedMedServer")


def main():
    parser = argparse.ArgumentParser(description="FedMed Flower server")
    parser.add_argument("--server-address", type=str, default=C.SERVER_ADDRESS)
    parser.add_argument("--num-rounds", type=int, default=C.NUM_ROUNDS)
    parser.add_argument("--min-available-clients", type=int, default=C.MIN_AVAILABLE_CLIENTS)
    parser.add_argument("--min-fit-clients", type=int, default=C.MIN_FIT_CLIENTS)
    parser.add_argument("--min-evaluate-clients", type=int, default=C.MIN_EVALUATE_CLIENTS)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info(f"{C.PROJECT_NAME} server v{C.VERSION} on {args.server_address}")
    logger.info(f"Rounds {args.num_rounds} | min available {args.min_available_clients} | "
                f"min fit {args.min_fit_clients} | min eval {args.min_evaluate_clients}")
    logger.info(f"Privacy: {C.privacy_settings()}")
    logger.info("=" * 60)

    strategy = FedMedStrategy(
        num_rounds=args.num_rounds,
        fraction_fit=1.0,
        fraction_evaluate=1.0,   # every hospital evaluates the global model every round
        min_fit_clients=args.min_fit_clients,
        min_evaluate_clients=args.min_evaluate_clients,
        min_available_clients=args.min_available_clients,
    )

    if C.MTLS_ENABLED:
        mtls.enforce_client_auth()

    start_server(
        server_address=args.server_address,
        config=ServerConfig(num_rounds=args.num_rounds),
        strategy=strategy,
        certificates=mtls.server_certificates(),
        grpc_max_message_length=C.GRPC_MAX_MESSAGE_LENGTH,
    )


if __name__ == "__main__":
    main()
