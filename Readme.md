# AI Engineering Repository

A comprehensive repository for AI/ML learning and practical projects, covering everything from foundational concepts to production-ready MLOps systems.

---

## 📚 Learning Path

This repository is structured to support a progressive learning journey:

- **Mathematical Foundations** - Linear algebra, calculus, and optimization
- **Statistics Essentials** - Probability, distributions, hypothesis testing
- **Data Science Skills** - Data manipulation, visualization, exploratory analysis
- **Traditional Machine Learning** - Supervised & unsupervised learning algorithms
- **Deep Learning Foundations** - Neural networks, CNNs, RNNs
- **Practical Implementation in Python** - PyTorch, TensorFlow, scikit-learn
- **Generative AI Fundamentals** - Diffusion models, VAEs, GANs
- **Large Language Models (LLMs)** - Transformers, attention mechanisms
- **Fine-tuning Large Language Models** - LoRA, QLoRA, prompt engineering
- **Reinforcement Learning with Human Feedback (RLHF)** - PPO, DPO
- **Retrieval-Augmented Generation (RAG)** - Vector stores, semantic search
- **Evaluating & Optimizing LLMs** - Benchmarking, inference optimization
- **AI Engineering Ethics & Safety** - Fairness, bias, explainability
- **Additional Resources & Career Paths** - Industry trends, interviews

---

## 📁 Repository Structure

```
ai-engineering/
├── 01__ml-projects/              # Machine Learning projects
│   └── text-classifier-hf/       # HuggingFace text classification
│       ├── notebooks/
│       │   └── demo.ipynb
│       └── pyproject.toml
│
├── 02__dl-projects/              # Deep Learning projects
│
├── 03__mlops_projects/           # Production ML systems
│   ├── 01__youtube-sentiment-analysis/
│   │   ├── notebooks/            # EDA & experimentation notebooks using marimo
│   │   ├── src/                  # ML pipeline source code
│   │   ├── fastapi-app/          # Model serving API
│   │   ├── yt-sentiment-chrome-plugin-frontend/  # Browser extension
│   │   ├── dvc.yaml              # DVC pipeline orchestration
│   │   ├── pyproject.toml        # Dependencies & metadata
│   │   └── README.md             # Project-specific documentation
│   │
│   └── 02__diabestes_mlops/      # Diabetes prediction MLOps
│       ├── main.py
│       ├── train.py
│       ├── Dockerfile
│       ├── k8s-deploy.yaml
│       └── requirements.txt
│
└── devbox.json                   # Development environment config
```

---

## 🚀 Projects Overview

### 1. **Text Classifier (HuggingFace)**
   - Location: `01__ml-projects/text-classifier-hf/`
   - Focus: Fine-tuning transformer models for text classification
   - Stack: Hugging Face Transformers, PyTorch

### 2. **YouTube Sentiment Analysis (MLOps)**
   - Location: `03__mlops_projects/01__youtube-sentiment-analysis/`
   - End-to-end MLOps system with:
     - **DVC Pipeline**: Automated data ingestion, preprocessing, training, evaluation
     - **MLflow**: Experiment tracking and model registry
     - **FastAPI**: Production-ready model serving with monitoring
     - **Chrome Extension**: Real-time sentiment analysis for YouTube videos
     - **Prometheus & Grafana**: System monitoring and visualization
   - Stack: LightGBM, FastAPI, DVC, MLflow, NLTK

### 3. **Diabetes Prediction (Kubernetes MLOps)**
   - Location: `03__mlops_projects/02__diabestes_mlops/`
   - Containerized ML model deployment on Kubernetes
   - Stack: Docker, Kubernetes, FastAPI

---

## 🛠️ Tech Stack

| Category | Technologies |
|----------|---------------|
| **ML/DL Frameworks** | PyTorch, TensorFlow, scikit-learn, LightGBM |
| **NLP & LLMs** | Hugging Face Transformers, NLTK, spaCy |
| **MLOps** | DVC, MLflow, Docker, Kubernetes |
| **API Frameworks** | FastAPI, Uvicorn |
| **Monitoring** | Prometheus, Grafana, Loki |
| **Package Management** | uv, pip |
| **Frontend** | HTML, CSS, JavaScript |

---

## ⚡ Quick Start

### Prerequisites
- Python 3.9+
- `uv` package manager (or pip)
- Docker & Docker Compose (for MLOps projects)

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd ai-engineering

# For specific projects, navigate to the project directory
cd 03__mlops_projects/01__youtube-sentiment-analysis

# Install dependencies
uv sync --frozen  # or: pip install -r requirements.txt
```

### Running Projects

**YouTube Sentiment Analysis:**
```bash
cd 03__mlops_projects/01__youtube-sentiment-analysis

# Run the DVC pipeline
dvc repro

# Start the FastAPI server
python -m fastapi run fastapi-app/main.py

# Launch MLflow UI
mlflow ui
```

---

## 📖 Learning Resources

Each project contains:
- **Jupyter Notebooks**: Detailed explanations, EDA, and experimentation
- **Source Code**: Production-quality implementations
- **README Files**: Project-specific documentation
- **Experiments**: Tracking of different model iterations and hyperparameters

---

## 🤝 Contributing

This is a learning repository. Feel free to:
- Extend existing projects with new models or techniques
- Add new projects following the established structure
- Improve documentation and add more examples
- Experiment with different algorithms and datasets

---

## 📝 License

[Add license information if applicable]

---

## 📧 Contact

[Add contact information if applicable]

---

**Last Updated**: June 2026

