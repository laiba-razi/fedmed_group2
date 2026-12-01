"""
FedMed - launch one Flower server and N hospital clients as separate processes.

Examples
    python launch_federated.py                              # plaintext FedAvg, mTLS on
    python launch_federated.py --he                          # + CKKS encrypted aggregation
    python launch_federated.py --he --dp --epsilon 3.2       # + Opacus DP-SGD
    python launch_federated.py --rounds 20 --epochs 2 --name fl_he_dp
    python launch_federated.py --he --dp --init-checkpoint checkpoints/public_pretrained.pth \
        --trainable head --lr 1e-3 --name ft_head_he_dp        # public pretraining + DP fine-tuning

Metrics stream to logs/<name>.json and checkpoints go to checkpoints/<name>/ (defaults:
logs/fl_metrics.json and checkpoints/, which the dashboard and viewer read).
With several GPUs, --gpus N places hospital k on GPU k mod N.
"""

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
logger = logging.getLogger("FedMedLauncher")

PROJECT_ROOT = Path(__file__).resolve().parent
CERTS_DIR = PROJECT_ROOT / "backend" / "privacy" / ".certs"


def ensure_certs(num_clients: int) -> None:
    needed = ["ca.crt", "server.pem", "server.key"] + [f"hospital{i + 1}.{e}" for i in range(num_clients) for e in ("pem", "key")]
    if not all((CERTS_DIR / n).exists() for n in needed):
        logger.info("Generating mTLS certificates...")
        subprocess.run(["bash", str(PROJECT_ROOT / "backend" / "privacy" / "generate_certs.sh"), str(num_clients)],
                       check=True, stdout=subprocess.DEVNULL)


def build_env(args) -> dict:
    env = dict(os.environ)
    env.update({
        "FEDMED_HE": "1" if args.he else "0",
        "FEDMED_DP": "1" if args.dp else "0",
        "FEDMED_MTLS": "0" if args.no_mtls else "1",
        "FEDMED_DP_EPSILON": str(args.epsilon),
        "FEDMED_ROUNDS": str(args.rounds),
        "FEDMED_LOCAL_EPOCHS": str(args.epochs),
        "FEDMED_CLIENTS": str(args.clients),
        "FEDMED_SERVER": args.address,
        "PYTHONUNBUFFERED": "1",
    })
    if args.init_checkpoint:
        env["FEDMED_INIT_CHECKPOINT"] = str(Path(args.init_checkpoint).resolve())
    env["FEDMED_TRAINABLE"] = args.trainable
    if args.lr is not None:
        env["FEDMED_LR"] = str(args.lr)
    if args.name:
        env["FEDMED_METRICS_FILE"] = str(PROJECT_ROOT / "logs" / f"{args.name}.json")
        env["FEDMED_CHECKPOINT_DIR"] = str(PROJECT_ROOT / "checkpoints" / args.name)
    return env


def launch(args) -> int:
    ensure_certs(args.clients)
    env = build_env(args)
    if args.he:   # key dealer: hospitals get the secret context, the server only the public one
        subprocess.run([sys.executable, "-c", "from backend.federated.he import generate_keys; generate_keys()"],
                       cwd=PROJECT_ROOT, env=env, check=True)

    logger.info(f"Server + {args.clients} hospitals | rounds={args.rounds} epochs={args.epochs} "
                f"HE={args.he} DP={args.dp} mTLS={not args.no_mtls}")
    procs = [("server", subprocess.Popen(
        [sys.executable, "-m", "backend.federated.server", "--num-rounds", str(args.rounds),
         "--min-available-clients", str(args.clients), "--min-fit-clients", str(args.min_fit),
         "--min-evaluate-clients", str(args.min_fit)], cwd=PROJECT_ROOT, env=env))]
    time.sleep(args.server_wait)
    for i in range(args.clients):
        client_env = dict(env)
        if args.gpus > 1:
            client_env["CUDA_VISIBLE_DEVICES"] = str(i % args.gpus)
        procs.append((f"hospital{i + 1}", subprocess.Popen(
            [sys.executable, "-m", "backend.federated.client", "--client-id", str(i),
             "--num-clients", str(args.clients), "--num-rounds", str(args.rounds), "--epochs", str(args.epochs)],
            cwd=PROJECT_ROOT, env=client_env)))
    def stop_all():
        for _, p in procs:
            if p.poll() is None:
                p.terminate()
        for _, p in procs:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()

    try:
        while procs[0][1].poll() is None:                      # until the server finishes
            crashed = [(n, p.returncode) for n, p in procs[1:] if p.poll() not in (None, 0)]
            if crashed and not args.tolerate_dropout:
                logger.error(f"Hospital process crashed {crashed}: stopping the run (use --tolerate-dropout "
                             f"to let the remaining hospitals continue).")
                stop_all()
                logger.info(f"Exit codes: { {n: p.returncode for n, p in procs} }")
                explain_signals(dict(crashed))
                return 1
            time.sleep(2)
        for _, p in procs[1:]:                                  # hospitals exit right after the server
            try:
                p.wait(timeout=120)
            except subprocess.TimeoutExpired:
                p.terminate()
    except KeyboardInterrupt:
        logger.info("Stopping...")
        stop_all()
        return 130
    codes = {name: p.returncode for name, p in procs}
    logger.info(f"Exit codes: {codes}")
    explain_signals(codes)
    return 0 if codes["server"] == 0 else 1


def explain_signals(codes: dict) -> None:
    killed = [n for n, c in codes.items() if c == -9]
    if killed:
        logger.error(f"{killed} killed by SIGKILL: almost always the Linux out-of-memory killer (RAM exhausted). "
                     f"Lower MAX_CASES / FEDMED_CACHE_RATE, or check per-process peak_rss_mb in the round log.")


def launch_simulation(num_clients: int = 3, num_rounds: int = 5, local_epochs: int = 1,
                      he: bool = False, dp: bool = False) -> int:
    """Programmatic entry point (used by the Streamlit app.py)."""
    argv = ["--clients", str(num_clients), "--rounds", str(num_rounds), "--epochs", str(local_epochs)]
    return launch(parse_args(argv + (["--he"] if he else []) + (["--dp"] if dp else [])))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Launch a FedMed federated run")
    ap.add_argument("--clients", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1, help="local epochs per round")
    ap.add_argument("--min-fit", type=int, default=2, help="round proceeds if this many hospitals respond")
    ap.add_argument("--he", action="store_true", help="CKKS homomorphic aggregation (TenSEAL)")
    ap.add_argument("--dp", action="store_true", help="Opacus DP-SGD on every hospital")
    ap.add_argument("--epsilon", type=float, default=3.2, help="target DP epsilon over the whole run")
    ap.add_argument("--no-mtls", action="store_true", help="server-only TLS instead of mutual TLS")
    ap.add_argument("--address", default="127.0.0.1:8080")
    ap.add_argument("--name", default=None, help="run name: logs/<name>.json + checkpoints/<name>/")
    ap.add_argument("--gpus", type=int, default=1, help="spread hospitals over this many GPUs")
    ap.add_argument("--init-checkpoint", default=None, help="start from this state_dict (e.g. public-pretrained)")
    ap.add_argument("--trainable", choices=["all", "head"], default="all",
                    help="'head' trains only the final output block (for DP fine-tuning)")
    ap.add_argument("--lr", type=float, default=None, help="learning rate (default FEDMED_LR / 1e-4)")
    ap.add_argument("--tolerate-dropout", action="store_true",
                    help="keep training if a hospital process dies (default: stop the whole run)")
    ap.add_argument("--server-wait", type=float, default=5.0)
    return ap.parse_args(argv)


if __name__ == "__main__":
    sys.exit(launch(parse_args()))
