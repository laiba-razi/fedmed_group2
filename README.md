# FedMed: Cross-Silo Privacy-Preserving Federated Learning Engine

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-MONAI_3D-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Flower](https://img.shields.io/badge/Flower-Flwr_FL-FF6F00?style=for-the-badge&logo=flower&logoColor=white)
![TenSEAL](https://img.shields.io/badge/TenSEAL-CKKS_Homomorphic-06B6D4?style=for-the-badge&logo=shield&logoColor=white)
![gRPC](https://img.shields.io/badge/gRPC-TLS_v1.3-244c5a?style=for-the-badge&logo=grpc&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**FedMed** is a cross-silo Federated Learning (FL) and Privacy-Preserving Machine Learning (PPML) platform designed for healthcare. It enables medical institutions to collaboratively train a shared 3D MONAI U-Net brain tumor segmentation model across global hospital nodes without transferring sensitive raw patient MRI scans outside local firewalls (designed with HIPAA/GDPR data-minimisation in mind).

---

## 🖼️ Application Screenshots & Live Demo

### 1. Landing Page & System Overview
![FedMed Landing Page](screenshots/landingpage.png)

### 2. Live Convergence Dashboard
![Live Convergence Dashboard](screenshots/dashboard.png)

### 3. 3D MRI Tumor Viewer & Evaluator
![3D MRI Viewer](screenshots/3D_MRI_Viewer.png)

### 4. PPML Cryptography Audit Terminal
![Privacy & Security Audit Terminal](screenshots/Privacy&Security.png)

---

## 📖 System Architecture

```mermaid
graph TD
    %% Custom Styles for Nodes
    classDef frontend fill:#1e293b,stroke:#3b82f6,stroke-width:2px,color:#fff,rx:5px,ry:5px;
    classDef server fill:#1e293b,stroke:#10b981,stroke-width:2px,color:#fff,rx:5px,ry:5px;
    classDef client fill:#1e293b,stroke:#6366f1,stroke-width:2px,color:#fff,rx:5px,ry:5px;
    classDef privacy fill:#334155,stroke:#f59e0b,stroke-width:1px,color:#fbbf24,stroke-dasharray: 5 5;

    %% Tier 1: Frontend
    subgraph UI [🖥️ Frontend Web Dashboard]
        direction LR
        React[React 18 + Vite + Tailwind CSS]:::frontend
        Dash[Live Convergence Dashboard]:::frontend
        Slicer[3D MRI Tumor Slicer]:::frontend
        Audit[PPML Audit Terminal]:::frontend
    end

    %% Tier 2: Backend Aggregation
    subgraph Backend [⚙️ Backend Core Engine]
        API[FastAPI Backend Server]:::server
        Flwr[Flower Server <br> Strategy: FedMed / FedAvg]:::server
        Store[(Metrics Storage <br> fl_metrics.json)]:::server
        
        API <--> Flwr
        Flwr --> Store
    end

    %% Connection between Frontend and Backend
    React <-->|REST API & WebSockets /ws/metrics| API

    %% Tier 3: Hospital Nodes
    subgraph Clients [🏥 Hospital Node Pipeline Local Execution]
        direction LR
        Silo1[Hospital Silo 1 <br> St. Jude]:::client
        Silo2[Hospital Silo 2 <br> Mayo Clinic]:::client
        Silo3[Hospital Silo 3 <br> Charité Berlin]:::client
    end

    %% FL Communication Loop
    Flwr <-->|gRPC mutual TLS| Silo1
    Flwr <-->|gRPC mutual TLS| Silo2
    Flwr <-->|gRPC mutual TLS| Silo3

    %% Privacy Engine Details (Linked to a node for context)
    subgraph LocalEngine [🔒 Local Privacy Engine Per Node]
        direction TB
        Model[PyTorch / MONAI <br> 3D U-Net Model]:::privacy
        DP["Opacus DP-SGD <br> target ε=3.2, δ=1e-5"]:::privacy
        HE["TenSEAL CKKS <br> Enc(n·w), server adds ciphertexts"]:::privacy
        
        Model --> DP --> HE
    end

    Silo1 -.->|Executes| LocalEngine

    %% --- Subgraph Background Styling (Removes default beige/grey fills) ---
    style UI fill:transparent,stroke:#475569,stroke-width:2px,stroke-dasharray: 5 5
    style Backend fill:transparent,stroke:#475569,stroke-width:2px,stroke-dasharray: 5 5
    style Clients fill:transparent,stroke:#475569,stroke-width:2px,stroke-dasharray: 5 5
    style LocalEngine fill:transparent,stroke:#f59e0b,stroke-width:1px,stroke-dasharray: 5 5
```

---

## 🛠️ Tech Stack & Key Modules

| Category | Technology | What it does in FedMed | Code |
| :--- | :--- | :--- | :--- |
| **FL orchestration** | **Flower (`flwr`)** | Server + 3 hospital clients; sample-weighted FedAvg; round 1 waits for every hospital, later rounds tolerate one dropping out (`min_fit_clients=2`). | `backend/federated/server.py`, `strategy.py`, `client.py` |
| **Model** | **PyTorch + MONAI** | 3D U-Net (residual units, instance norm), 4 MRI channels → 4 classes, DiceCE loss, 128³ patches. | `model.py`, `losses.py`, `dataset.py` |
| **Evaluation** | **MONAI sliding window** | Whole-volume sliding-window inference; Dice on BraTS regions **WT / TC / ET** (background excluded), headline = their mean. | `metrics.py` |
| **Homomorphic encryption** | **TenSEAL CKKS** | Hospitals send Enc(n_k·w_k) (N=8192, moduli [60,60], scale 2⁴⁰, 4,096 values per ciphertext, ~154 MB per hospital per round). The server adds ciphertexts with the **public context only** and never sees a plaintext weight; hospitals decrypt the sum and divide by N. | `he.py` |
| **Differential privacy** | **Opacus DP-SGD** | Per-sample gradient clipping + Gaussian noise on every hospital; noise calibrated so the **RDP accountant** reaches the target (ε, δ) = (3.2, 10⁻⁵) over the whole run; ε spent is logged every round. | `client.py` |
| **Transport security** | **gRPC mutual TLS** | Server requires a CA-signed client certificate from every hospital (Flower's default is server-only TLS). | `mtls.py`, `backend/privacy/generate_certs.sh` |
| **Backend API** | **FastAPI** | Launches real runs, streams the round log over WebSocket, privacy audit, MRI slices with predictions. | `backend/api.py`, `backend/viewer.py` |
| **Frontend** | **React + Vite + Recharts** | Live Dice curves vs. centralized baseline, per-hospital telemetry, MRI viewer (ground truth vs. both models), privacy audit. | `frontend/src/components/` |

---

## 🚀 Quick Start

### 1. Setup
```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.10–3.13 (TenSEAL wheels)
pip install -r requirements.txt
backend/privacy/generate_certs.sh 3                    # CA, server cert, hospital1..3 client certs
export FEDMED_DATASET_ROOT=/path/to/BraTS2023-GLI      # folder of BraTS-GLI-xxxxx-xxx/ case folders
```

### 2. Train
```bash
python -m backend.federated.centralized --epochs 20                # pooled baseline (upper bound)
python launch_federated.py --rounds 20                              # FedAvg, mTLS
python launch_federated.py --rounds 20 --he --name fl_he            # + CKKS encrypted aggregation
python launch_federated.py --rounds 20 --he --dp --epsilon 3.2 --name fl_he_dp   # + DP-SGD
```
Metrics go to `logs/<name>.json` (default `logs/fl_metrics.json`), checkpoints to `checkpoints/`.
See [RUNNING_EXPERIMENTS.md](RUNNING_EXPERIMENTS.md) for running the full experiment on a Kaggle/Colab GPU.

### 3. Dashboard
```bash
python -m backend.api                      # http://127.0.0.1:8000
cd frontend && npm install && npm run dev  # http://localhost:5173
```

No GPU or dataset? `python -m backend.privacy.generate_synthetic_brats --out datasets/synthetic_brats`
creates small BraTS-format cases for smoke tests (not for reporting results).

---

## 🧪 Tests

```bash
python -m pytest test_federated.py -v
```
9 tests: partitioning (disjoint, complete), BraTS region Dice conventions, plaintext FedAvg + checkpoint,
**CKKS aggregation equals FedAvg and the server context cannot decrypt**, and **mutual TLS** (a CA-signed
hospital connects; no certificate, a foreign-CA certificate, or plaintext is refused).
See [tests/test_tls_security.md](tests/test_tls_security.md).

---

## 📊 Experimental Results

**Setup** (Kaggle, 2× T4): BraTS 2021 training cases (the same patients as the BraTS 2023 GLI training set),
240-case seeded subset → **36 held-out test cases** (no hospital ever sees them) + 3 hospitals × (54 train / 14 val).
3D U-Net (4.8 M params), 128³ patches, sliding-window inference, Dice on BraTS regions WT/TC/ET.
Same budget for every setting: 15 epochs centralized vs 15 rounds × 1 local epoch federated.
Each model is selected on validation and scored **once** on the test cases.

| Setting | TEST Dice (mean) | WT | TC | ET | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Centralized (pooled data) | **0.743** | 0.841 | 0.706 | 0.683 | upper bound; data leaves hospitals |
| FedAvg (mTLS) | 0.645 | 0.750 | 0.625 | 0.560 | raw MRI never leaves a hospital |
| FedAvg + CKKS | **0.657** | 0.776 | 0.640 | 0.555 | server only sees ciphertext; 154 MB/hospital/round (8× plaintext), +8% wall time |
| FedAvg + CKKS + DP-SGD (ε = 3.2, δ = 1e-5) | 0.013 | 0.023 | 0.013 | 0.004 | model does not learn: see below |

**Findings**
- **Encryption is free in accuracy**: CKKS aggregation matches plaintext FedAvg (difference within run-to-run noise; unit test: max error 1e-8). Cost: 154 MB per hospital per round, 6 s to encrypt, 2 s to aggregate, 42 vs 39 min total.
- **The federated gap is mostly optimisation budget**: both FL runs were still improving at round 15. Each round advances the averaged model by ~54 steps vs 162 per centralized epoch, so FL had about a third of the sequential updates.
- **DP-SGD at ε = 3.2 destroys utility at this data scale**: with batch size 1, per-step Gaussian noise (σ·C = 1.06) is as large as the clipped gradient itself, and the noise vector's norm is ≈ √(4.8 M params) ≈ 2,300× larger than that. With only 54 patients per hospital there are no large batches to average it out. ε was accounted exactly (1.34 → 3.20 over 15 rounds). Useful DP here needs far more patients per hospital, client-level DP across many hospitals, or DP on a small subset of parameters.

Raw numbers: `logs/results_summary.md`, `logs/test_results.json`, per-round logs in `logs/<run>.json`.

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for more information.
