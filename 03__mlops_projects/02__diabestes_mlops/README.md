# Diabetes MLOps Project

A simple, production-ready MLOps pipeline for training and deploying a Machine Learning model to predict diabetes. The project uses a Random Forest Classifier trained on the Pima Indians Diabetes Dataset, serves predictions via a FastAPI web service, and provides configuration files for Docker containerization and Kubernetes deployment.

---

## 📂 Project Structure

*   `train.py`: Fetches the diabetes dataset, trains a Random Forest model using `scikit-learn`, and saves the serialized model as `diabetes_model.pkl`.
*   `main.py`: A FastAPI web server that loads the trained model and exposes endpoints for serving predictions.
*   `Dockerfile`: Defines the container image configuration to package the FastAPI application and its dependencies.
*   `k8s-deploy.yaml`: Kubernetes configuration containing a Deployment (2 replicas) and a Service (LoadBalancer) to deploy the application on a cluster.
*   `requirements.txt`: Lists all Python package dependencies required to run the project.
*   `diabetes_model.pkl`: The serialized, trained Random Forest model (generated after running `train.py`).

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have the following installed:
*   Python (version specified in `.python-version`, e.g., 3.10)
*   Docker (optional, for containerized run)
*   kubectl & access to a Kubernetes cluster (optional, for K8s deployment)

### 2. Installation & Setup
Create a virtual environment and install the required dependencies:

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Linux/macOS:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Model Training
To train the Random Forest model and save the serialized model artifact:

```bash
python train.py
```
This will fetch the dataset, train the model, print the columns used, and output `diabetes_model.pkl`.

### 4. Running the FastAPI Application Locally
Start the FastAPI server using the `fastapi` CLI:

```bash
fastapi dev main.py
```
Alternatively, you can run it via `uvicorn`:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`. You can access the auto-generated Swagger documentation at `http://localhost:8000/docs`.

---

## 🐳 Docker Deployment

To containerize the FastAPI application:

### 1. Build the Docker Image
```bash
docker build -t diabetes-api:latest .
```

### 2. Run the Container
```bash
docker run -d -p 8000:8000 --name diabetes-prediction-service diabetes-api:latest
```
Test the API by navigating to `http://localhost:8000/`.

---

## ☸️ Kubernetes Deployment

The project includes configurations for deploying the containerized application onto a Kubernetes cluster.

### 1. Update the Deployment Image (Optional)
In `k8s-deploy.yaml`, check the image name under the container spec (currently configured as `shaharyarshakir/diabetes-api:latest`). Update this to your own registry path if necessary.

### 2. Apply the Configuration
Deploy the application and expose it via a LoadBalancer service:

```bash
kubectl apply -f k8s-deploy.yaml
```

### 3. Verify Deployment
Check the status of the pods and services:

```bash
# View running pods
kubectl get pods -l app=diabetes-api

# View service external IP
kubectl get svc diabetes-api-service
```
Once the LoadBalancer is provisioned, you can access the application using the external IP on port `80`.
