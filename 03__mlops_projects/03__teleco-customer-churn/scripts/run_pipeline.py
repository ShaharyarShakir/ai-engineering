#!/usr/bin/env python3

import os
import sys
import time
import argparse
import json
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from xgboost import XGBClassifier

# =========================
# PATH FIX
# =========================
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.load_data import load_data
from src.data.preprocess import preprocess_data
from src.features.build_features import build_features
from src.utils.quality_gate import DataQualityGate


# =========================
# MAIN PIPELINE
# =========================
def main(args):

    # -------------------------
    # MLflow CONFIG (CLEAN)
    # -------------------------
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )

    mlflow.set_experiment(args.experiment)

    run = mlflow.start_run()

    try:
        # =========================
        # PARAM LOGGING
        # =========================
        mlflow.log_params({
            "model": "xgboost",
            "threshold": args.threshold,
            "test_size": args.test_size
        })

        # =========================
        # 1. LOAD DATA
        # =========================
        print("🔄 Loading data...")
        df = load_data(args.input)
        print(f"Loaded: {df.shape}")

        # =========================
        # 2. QUALITY GATE (HARD STOP)
        # =========================
        DataQualityGate().run(df)

        # =========================
        # 3. PREPROCESSING
        # =========================
        print("🧹 Preprocessing...")
        df = preprocess_data(df)

        # =========================
        # 4. FEATURE ENGINEERING
        # =========================
        print("🛠 Building features...")

        target = args.target
        df_enc = build_features(df, target_col=target)

        # ensure model-safe numeric types
        for c in df_enc.select_dtypes(include=["bool"]).columns:
            df_enc[c] = df_enc[c].astype(int)

        # =========================
        # SAVE FEATURE SCHEMA (CRITICAL FIX)
        # =========================
        feature_cols = df_enc.drop(columns=[target]).columns.tolist()

        os.makedirs("artifacts", exist_ok=True)

        with open("artifacts/feature_columns.json", "w") as f:
            json.dump(feature_cols, f)

        mlflow.log_artifact("artifacts/feature_columns.json")

        # =========================
        # 5. SPLIT
        # =========================
        X = df_enc.drop(columns=[target])
        y = df_enc[target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=args.test_size,
            stratify=y,
            random_state=42
        )

        # =========================
        # 6. MODEL
        # =========================
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

        model = XGBClassifier(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
            scale_pos_weight=scale_pos_weight
        )

        print("🤖 Training model...")
        start = time.time()
        model.fit(X_train, y_train)
        mlflow.log_metric("train_time", time.time() - start)

        # =========================
        # 7. EVALUATION
        # =========================
        print("📊 Evaluating...")

        proba = model.predict_proba(X_test)[:, 1]
        y_pred = (proba >= args.threshold).astype(int)

        metrics = {
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, proba),
        }

        mlflow.log_metrics(metrics)

        print(f"F1: {metrics['f1']:.3f} | ROC AUC: {metrics['roc_auc']:.3f}")

        # =========================
        # 8. SAVE MODEL (FIXED + SAFE)
        # =========================
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=X_train.iloc[:5],
            registered_model_name="telco-churn-model",
            skops_trusted_types=["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]
        )

        print("✅ Model logged & registered")

        # =========================
        # END RUN SUCCESS
        # =========================
        mlflow.end_run(status="FINISHED")

    except Exception as e:
        mlflow.end_run(status="FAILED")
        raise e


# =========================
# CLI
# =========================
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--target", type=str, default="Churn")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--experiment", type=str, default="Telco Churn")

    args = parser.parse_args()
    main(args)