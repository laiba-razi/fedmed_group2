"""
FedMed - FastAPI backend for the React dashboard.

  POST /api/launch        start a REAL federated run (launch_federated.py) in the background
  POST /api/stop          stop it
  GET  /api/status        is a run active, its exit code, dataset availability
  GET  /api/metrics       round log written by the Flower strategy + centralized baseline
  WS   /ws/metrics        pushes the round log whenever the strategy rewrites it
  GET  /api/nodes         per-hospital telemetry from the latest round
  GET  /api/privacy-audit DP epsilon, CKKS sizes/timings, certificates (from real artefacts)
  GET  /api/mri-sample    real MRI slice + ground truth + model predictions (PNG overlays)

    python -m backend.api            (serves on http://127.0.0.1:8000)
"""

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional, Set

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.federated import config as C
from backend.federated.crypto import get_privacy_telemetry

app = FastAPI(title="FedMed API Server", version=C.VERSION)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])

PROJECT_ROOT = C.PROJECT_ROOT
METRICS_FILE = C.METRICS_FILE
EMPTY_METRICS = {"project": C.PROJECT_NAME, "status": "idle", "num_rounds_completed": 0,
                 "best_dice_score": 0.0, "rounds": []}

run_process: Optional[subprocess.Popen] = None
run_log_path = C.METRICS_DIR / "launcher.log"
active_websockets: Set[WebSocket] = set()


def _read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def current_metrics() -> dict:
    data = _read_json(METRICS_FILE) or dict(EMPTY_METRICS)
    data["centralized"] = _read_json(C.CENTRALIZED_METRICS_FILE)
    data["is_running"] = run_process is not None and run_process.poll() is None
    return data


@app.get("/")
def root():
    return {"message": "FedMed FastAPI Backend Active", "status": "ONLINE", "version": C.VERSION}


@app.get("/api/metrics")
def get_metrics():
    return current_metrics()


@app.post("/api/reset")
def reset_metrics():
    if run_process is not None and run_process.poll() is None:
        raise HTTPException(409, "A run is in progress; stop it first.")
    METRICS_FILE.write_text(json.dumps(EMPTY_METRICS, indent=2))
    return {"status": "SUCCESS", "message": "Metrics reset."}


@app.get("/api/nodes")
def get_nodes():
    rounds = (current_metrics() or {}).get("rounds", [])
    clients = rounds[-1].get("clients", []) if rounds else []
    running = run_process is not None and run_process.poll() is None
    nodes = []
    for c in clients:
        nodes.append({
            "id": f"Node-{c['client_id'] + 1}",
            "name": c.get("name"),
            "train_cases": c.get("num_train"),
            "val_cases": c.get("num_val"),
            "loss": c.get("train_loss"),
            "dice": c.get("dice_mean"),
            "dp_epsilon": c.get("dp_epsilon"),
            "ciphertext_mb": c.get("he_ciphertext_mb"),
            "train_seconds": c.get("train_seconds"),
            "status": "TRAINING" if running else "DONE",
        })
    return nodes


# ------------------------------------------------------------------ live metrics
async def _broadcast(data: dict) -> None:
    dead = set()
    for ws in list(active_websockets):
        try:
            await ws.send_json(data)
        except Exception:
            dead.add(ws)
    active_websockets.difference_update(dead)


async def _watch_metrics_file() -> None:
    """Push the round log to every dashboard whenever the Flower strategy rewrites it."""
    last_mtime = None
    while True:
        try:
            mtime = METRICS_FILE.stat().st_mtime if METRICS_FILE.exists() else None
            if mtime != last_mtime:
                last_mtime = mtime
                if active_websockets:
                    await _broadcast(current_metrics())
        except Exception:
            pass
        await asyncio.sleep(1.0)


@app.on_event("startup")
async def _start_watcher():
    asyncio.create_task(_watch_metrics_file())


@app.websocket("/ws/metrics")
async def websocket_metrics_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_websockets.add(websocket)
    await websocket.send_json(current_metrics())
    try:
        while True:
            await websocket.receive_text()   # heartbeats
    except WebSocketDisconnect:
        active_websockets.discard(websocket)


# ------------------------------------------------------------------ runs
class LaunchRequest(BaseModel):
    num_rounds: int = Field(5, ge=1, le=200)
    num_clients: int = Field(3, ge=2, le=10)
    local_epochs: int = Field(1, ge=1, le=20)
    he: bool = False
    dp: bool = False
    epsilon: float = Field(3.2, gt=0)


def _dataset_status() -> dict:
    root = C.DATASET_ROOT
    n = sum(1 for p in root.iterdir() if p.is_dir()) if root.exists() else 0
    return {"dataset_root": str(root), "dataset_found": n > 0, "num_case_folders": n}


@app.post("/api/launch")
def launch_fl(req: LaunchRequest):
    global run_process
    if run_process is not None and run_process.poll() is None:
        raise HTTPException(409, "A federated run is already in progress.")
    ds = _dataset_status()
    if not ds["dataset_found"]:
        raise HTTPException(400, f"No dataset at {ds['dataset_root']}. Set FEDMED_DATASET_ROOT to the BraTS 2023 "
                                 f"folder (or generate test cases with backend/privacy/generate_synthetic_brats.py).")
    cmd = [sys.executable, "launch_federated.py", "--rounds", str(req.num_rounds), "--clients", str(req.num_clients),
           "--epochs", str(req.local_epochs), "--epsilon", str(req.epsilon)]
    if req.he:
        cmd.append("--he")
    if req.dp:
        cmd.append("--dp")
    METRICS_FILE.write_text(json.dumps({
        **EMPTY_METRICS, "status": "starting", "num_rounds_planned": req.num_rounds,
        "privacy": {**C.privacy_settings(), "he_enabled": req.he, "dp_enabled": req.dp,
                    "dp_target_epsilon": req.epsilon, "mtls_enabled": True},
    }, indent=2))
    log = open(run_log_path, "w")
    run_process = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)
    return {"status": "STARTED", "pid": run_process.pid,
            "message": f"Launched Flower server + {req.num_clients} hospitals: {req.num_rounds} rounds, "
                       f"HE={'on' if req.he else 'off'}, DP={'on (eps ' + str(req.epsilon) + ')' if req.dp else 'off'}, mTLS on."}


@app.post("/api/stop")
def stop_fl():
    if run_process is None or run_process.poll() is not None:
        return {"status": "IDLE"}
    run_process.terminate()
    return {"status": "STOPPING"}


@app.get("/api/status")
def get_status():
    running = run_process is not None and run_process.poll() is None
    return {"is_running": running,
            "exit_code": None if run_process is None or running else run_process.returncode,
            "metrics_available": METRICS_FILE.exists(), **_dataset_status()}


# ------------------------------------------------------------------ privacy + viewer
@app.get("/api/privacy-audit")
def get_privacy_audit():
    return get_privacy_telemetry(METRICS_FILE)


@app.get("/api/mri-sample")
def get_mri_sample(slice_idx: int = 78, modality: str = "t2f", wt: bool = True, tc: bool = True, et: bool = True,
                   case_id: Optional[str] = None):
    from backend.viewer import ViewerUnavailable, slice_payload
    try:
        return slice_payload(slice_idx, modality, {"WT": wt, "TC": tc, "ET": et}, case_id)
    except ViewerUnavailable as e:
        raise HTTPException(404, str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.api:app", host="127.0.0.1", port=8000, reload=False)
