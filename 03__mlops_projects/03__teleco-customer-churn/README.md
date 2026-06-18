# 🔮 Telco Customer Churn MLOps Pipeline

[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.137.2%2B-009688.svg?style=flat&logo=FastAPI&logoColor=white)](https://fastapi.tiangolo.com/)
[![Gradio](https://img.shields.io/badge/Gradio-6.19.0%2B-orange.svg)](https://gradio.app/)
[![MLflow](https://img.shields.io/badge/MLflow-3.14.0%2B-blueviolet.svg?style=flat&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2.0%2B-red.svg)](https://xgboost.readthedocs.io/)
[![DVC](https://img.shields.io/badge/DVC-3.67.1%2B-9cf.svg?style=flat&logo=data-version-control&logoColor=white)](https://dvc.org/)
[![Docker](https://img.shields.io/badge/Docker-enabled-blue.svg?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)

A production-grade, end-to-end Machine Learning Operations (MLOps) project designed to predict customer churn in the telecom industry. This repository implements automated data validation, feature engineering consistency checks, experiment tracking, model registry, and containerized deployment with FastAPI and a Gradio web interface.

---

## 🏛️ Project Architecture

The pipeline consists of modular steps starting from raw data ingestion to production serving, with rigorous quality controls and experiment tracking at every phase.

```mermaid
graph TD
    A[raw_data.csv / DVC] -->|Load| B[data/load_data.py]
    B --> C[utils/quality_gate.py <br/> Pandera Validation]
    C -->|Pass| D[data/preprocess.py]
    C -->|Fail| Z[Hard Stop / MLflow Log Alert]
    D --> E[features/build_features.py]
    E -->|Save Feature Schema| F[artifacts/feature_columns.json]
    E --> G[scripts/run_pipeline.py]
    G -->|Train XGBoost / Hyperparameters| H[MLflow Experiment Tracking]
    G -->|Register Model| I[MLflow Model Registry]
    I -->|Copy Model Artifacts| J[Dockerfile / Production Serve]
    J --> K[FastAPI API /predict]
    J --> L[Gradio UI /ui]
```

---

## ✨ Key Features

*   **Package Management with `uv`**: Uses Astral's lightning-fast Python package resolver (`uv`) for deterministic, reproducible environment installations.
*   **Data Version Control (DVC)**: Tracks datasets (like `raw_data.csv`) locally using `dvc_remote` as a mocked remote storage configuration.
*   **Data Validation Gate**: Employs **Pandera** schema validation checks as a hard gate. Prevents dirty, corrupted, or skewed data from reaching downstream training processes.
*   **Training/Serving Feature Consistency**: Uses a deterministic binary encoding map and feature alignment checks (`src/serving/interface.py`) to eliminate train-serve feature skew.
*   **Experiment Tracking**: Full-lifecycle tracking (hyperparameters, precision, recall, f1, roc_auc, trained XGBoost weights, and feature schemas) via local SQLite-backed MLflow tracking server.
*   **Interactive Web UI & REST API**: Integrates **FastAPI** for low-latency predictions and mounts a **Gradio** web interface at `/ui` for manual sandbox testing.
*   **Containerized Portability**: Packaged with a Dockerfile and `docker-compose` setups for quick containerized service orchestration.

---

## 📂 Project Structure

```bash
├── .dvc/                   # DVC metadata and config files
├── .github/workflows/      # CI/CD workflows (GitHub Actions)
│   └── ci.yaml             # Docker image build and push workflow
├── artifacts/              # Feature columns configuration schemas
├── data/
│   └── processed/          # Preprocessed/engineered training data
├── dvc_remote/             # Mocked local DVC remote storage
├── notebooks/              # Exploration and modeling scratchpads
├── scripts/
│   ├── data/
│   ├── prepare_processed_data.py   # Processes raw data and builds features
│   ├── run_pipeline.py             # Main end-to-end training pipeline
│   ├── test_fastapi.py             # Validates FastAPI local endpoint
│   ├── test_pipeline_phase1_data_features.py # Runs Phase 1 verification
│   └── test_pipeline_phase2_modeling.py      # Optuna hyperparameter tuner
├── src/
│   ├── app/
│   │   ├── app.py          # Development FastAPI + Gradio server configuration
│   │   └── main.py         # Production FastAPI + Gradio server configuration
│   ├── data/
│   │   ├── load_data.py    # Raw data loading utils
│   │   └── preprocess.py   # Cleaning and formatting steps
│   ├── features/
│   │   └── build_features.py # Categorical encoding and type conversions
│   ├── models/
│   │   ├── evaluate.py     # Evaluation metrics and outputs
│   │   ├── train.py        # Model fitting
│   │   └── tune.py         # Hyperparameter search utilities
│   ├── serving/
│   │   └── interface.py    # Production inference and feature transformation logic
│   └── utils/
│       ├── pandera_validation.py  # Pandera validation schemas
│       ├── quality_gate.py        # Hard-stop data quality checks
│       └── utils.py               # Miscellaneous project helpers
├── Dockerfile              # Production FastAPI/Gradio app container configuration
├── docker-compose.yaml     # Orchestrates the local MLflow registry server
├── pyproject.toml          # PEP 621 metadata & dependency specifications
└── README.md               # You are here!
```

---

## 🚀 Getting Started

### 1. Prerequisites & Environment Setup

This project uses `uv` for python environments. Ensure you have it installed:

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Sync dependencies and set up your local virtual environment:

```bash
# Sync dependencies and build virtual env (.venv)
uv sync
```

### 2. Configure Local Secrets

Create a `.secrets` file in the root directory (or inject variables during your CI/CD steps) to configure Docker Hub:

```ini
DOCKERHUB_USERNAME=your_username
DOCKERHUB_TOKEN=your_dockerhub_personal_access_token
```

---

## 📊 Data Version Control (DVC)

We use DVC to track datasets separate from git code history.

```bash
# Pull the latest tracked datasets from local_storage
uv run dvc pull
```

To prepare your dataset and execute processing steps manually:

```bash
# Read raw data, run Pandera validation, and save processed features
uv run python scripts/prepare_processed_data.py
```

---

## 🏃‍♂️ Running the Pipeline

### 1. Launch MLflow Server

To track metrics, parameters, and register models, spin up the MLflow server:

```bash
# Start MLflow via Docker Compose
docker compose up -d
```

The MLflow UI will be available at `http://localhost:5000`.

### 2. Execute Training Pipeline

Execute the full training pipeline script. This processes the raw data, validates it via Pandera, trains an XGBoost model, logs metrics/artifacts to MLflow, and registers the model:

```bash
uv run python scripts/run_pipeline.py --input raw_data.csv --experiment "Telco Churn"
```

> [!NOTE]
> Training automatically uses `scale_pos_weight` inside `XGBClassifier` to balance the positive/negative churn ratio and optimize the recall of at-risk customers.

---

## 🖥️ Model Serving

The serving application exposes both a programmatic REST API and an interactive web UI.

### 1. Running Locally (Development)

Run the FastAPI application (which mounts Gradio at `/ui`):

```bash
# Runs fastapi server on http://localhost:8000
uv run fastapi run src/app/main.py --port 8000
```

*   **Interactive Swagger Docs**: `http://localhost:8000/docs`
*   **Gradio Web App**: `http://localhost:8000/ui`

### 2. API Schema Examples

#### Predict Churn (`POST /predict`)

**Payload:**
```json
{
  "gender": "Male",
  "Partner": "Yes",
  "Dependents": "No",
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "tenure": 5,
  "MonthlyCharges": 70.35,
  "TotalCharges": 350.75
}
```

**Response:**
```json
{
  "prediction": "Likely to churn"
}
```

---

## 🐳 Docker Deployment

To build and run the production-ready application within Docker:

```bash
# Build the container locally
docker build -t telco-churn-service:latest .

# Run the container
docker run -p 8000:8000 telco-churn-service:latest
```

Once running, access the REST API endpoints and Gradio client playground directly.

---

## 🧪 Testing and Validation

Validate different parts of the pipeline using the built-in test scripts:

| Test Script | Target Component | Purpose |
| :--- | :--- | :--- |
| `scripts/test_pipeline_phase1_data_features.py` | ETL / Feature Engineering | Verifies load, preprocessing, and one-hot/binary transformation stability. |
| `scripts/test_pipeline_phase2_modeling.py` | Training & Tuning | Performs Optuna hyperparameter optimization to find the best XGBoost configuration. |
| `scripts/test_fastapi.py` | API / Inference Serving | Simulates a prediction payload against a running local API instance. |
