FROM python:3.12-slim

# Install uv.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Copy the application into the container.
COPY . /app

# Copy the trained ML model and feature columns to the production model path.
COPY mlruns/3/models/m-d62103b46dfb4b66b5b895f62acbcfa8/artifacts /app/model
COPY artifacts/feature_columns.json /app/model/feature_columns.json

# Install the application dependencies.
WORKDIR /app
RUN uv sync --frozen --no-cache

# Run the application.
CMD ["/app/.venv/bin/fastapi", "run", "src/app/main.py", "--port", "8000", "--host", "0.0.0.0"]