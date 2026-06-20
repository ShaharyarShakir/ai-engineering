# 🚀 MLOps Production-Grade Projects Portfolio

Welcome to the **MLOps Projects Portfolio**. This repository is a curated collection of production-ready, end-to-end Machine Learning Operations (MLOps) systems. Each project demonstrates best practices in data validation, experiment tracking, pipeline orchestration, model serving, containerization, and cloud-native deployments using modern tools like **DVC, ZenML, MLflow, FastAPI, Gradio, Docker, and Kubernetes**.

---

## 📊 Projects Overview & Comparison

| Project | Domain | Model Type | Orchestration / DVC | Experiment Tracking | Serving Interface | Deployment |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [**01. YouTube Sentiment Analysis**](https://github.com/ShaharyarShakir/youtube_sentiment_analysis) | Sentiment NLP | LightGBM + TF-IDF | **DVC** | **MLflow** | FastAPI + **Chrome Extension** | Docker, MLflow Docker Compose |
| [**02. Diabetes Predictor**](https://github.com/ShaharyarShakir/diabetes_mlops) | Healthcare | Random Forest | Manual Scripts | None | FastAPI REST API | Docker + **Kubernetes (2 Replicas)** |
| [**03. Telco Customer Churn**](https://github.com/ShaharyarShakir/telco-customer-churn-mlops) | Customer Success | XGBoost | **DVC** (Local Mock) | **MLflow** (SQLite back) | FastAPI + **Gradio UI** (`/ui`) | Docker, MLflow Docker Compose |
| [**04. Ames House Price Predictor**](https://github.com/ShaharyarShakir/prices-predictor-system) | Real Estate | Linear Regression | **ZenML** | **MLflow** | Local Daemon Server | Docker Stack Integration |

---

## 🏛️ General Repository Structure

The workspace is organized into separate, self-contained project directories:

```text
.
├── 01__youtube-sentiment-analysis/  # YouTube comments NLP analyzer & Chrome Extension
├── 02__diabestes_mlops/             # Light-weight K8s deployment of a Random Forest Classifier
├── 03__teleco-customer-churn/       # Pandera validation & XGBoost model serving API + Gradio UI
├── 04__prices-predictor-system/     # ZenML-based housing price prediction pipeline
└── README.md                         # This main portfolio entrypoint
```

---

## 🛠️ Project Deep-Dives

### 1. 🎥 YouTube Sentiment Analysis (MLOps)
An automated pipeline that trains a LightGBM model to predict the sentiment of comments scraped from YouTube videos, served via FastAPI and consumed by a custom Chrome extension frontend.

*   **Key Highlights**:
    *   **Automated Pipeline**: Orchestrated using **DVC** for ingestion, preprocessing, training, and evaluation.
    *   **Experiment Tracking**: Hyperparameters and evaluations logged to **MLflow**.
    *   **Interactive Extension**: Real-time Chrome extension parses YouTube pages and renders sentiment distributions directly in the browser.
*   **Technologies**: LightGBM, NLTK, FastAPI, DVC, MLflow, Chrome Extensions API, `uv`.
*   **Quick Start**:
    ```bash
    cd 01__youtube-sentiment-analysis
    uv sync --frozen
    dvc repro
    docker-compose up -d  # MLflow
    cd fastapi-app && uvicorn main:app --reload
    ```
*   📄 Learn more in the [YouTube Sentiment README](file:///home/shaharyar/01__git_repos/ai-enginnering/03__mlops_projects/01__youtube-sentiment-analysis/README.md).

---

### 2. 🩺 Diabetes MLOps
A production-ready pipeline predicting diabetes risk, packaged inside a Docker image, and deployed to a local or production Kubernetes cluster with high availability configurations.

*   **Key Highlights**:
    *   **Containerized Portability**: Clean Dockerfile packaging the web service.
    *   **Kubernetes Ready**: Complete `k8s-deploy.yaml` setting up a LoadBalancer service and 2 pod replicas.
*   **Technologies**: Scikit-Learn (Random Forest), FastAPI, Docker, Kubernetes (`kubectl`).
*   **Quick Start**:
    ```bash
    cd 02__diabestes_mlops
    python -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    python train.py
    uvicorn main:app --reload
    # Build & Deploy
    docker build -t diabetes-api:latest .
    kubectl apply -f k8s-deploy.yaml
    ```
*   📄 Learn more in the [Diabetes MLOps README](file:///home/shaharyar/01__git_repos/ai-enginnering/03__mlops_projects/02__diabestes_mlops/README.md).

---

### 3. 🔮 Telco Customer Churn
A production-grade customer churn predictor featuring hard data-validation gates, feature alignment guards to prevent train-serve skew, and a hybrid Gradio web sandbox.

*   **Key Highlights**:
    *   **Quality Gate**: **Pandera** checks for schema stability, blocking corrupted/skewed datasets.
    *   **Model Serving & UI**: Exposes a low-latency API and a Gradio client dashboard side-by-side.
    *   **CI/CD Pipeline**: GitHub Actions workflows to build and push Docker images.
*   **Technologies**: XGBoost, Pandera, DVC, MLflow, FastAPI, Gradio, GitHub Actions, `uv`.
*   **Quick Start**:
    ```bash
    cd 03__teleco-customer-churn
    uv sync
    docker compose up -d  # Start SQLite MLflow server
    uv run python scripts/run_pipeline.py --input raw_data.csv --experiment "Telco Churn"
    uv run fastapi run src/app/main.py --port 8000
    ```
*   📄 Learn more in the [Telco Customer Churn README](file:///home/shaharyar/01__git_repos/ai-enginnering/03__mlops_projects/03__teleco-customer-churn/README.md).

---

### 4. 🏡 Prices Predictor System
An continuous-delivery pipeline designed to forecast Ames housing prices, orchestrating preprocessing, training, and deployment steps inside ZenML stacks.

*   **Key Highlights**:
    *   **Workflow Orchestration**: Defined via **ZenML** pipelines separating data splitting, outlier detection, and training.
    *   **Continuous Deployment**: Active daemon process that dynamically re-deploys updated models.
*   **Technologies**: ZenML, MLflow, Scikit-Learn (Linear Regression), Pandas, Click.
*   **Quick Start**:
    ```bash
    cd 04__prices-predictor-system
    pip install -r requirements.txt
    zenml integration install mlflow -y
    python run_pipeline.py
    python run_deployment.py
    ```

---

## ⚡ Environment & Package Management Tips

This repository uses two primary methods for package management depending on the subproject:
1. **`uv` (Recommended)**: Used in projects `01` and `03` for blazing fast, deterministic installations using `uv.lock`. Make sure to install `uv` via `curl -LsSf https://astral.sh/uv/install.sh | sh` or your package manager.
2. **`pip` / `requirements.txt`**: Used in projects `02` and `04` for standard Python environments.
