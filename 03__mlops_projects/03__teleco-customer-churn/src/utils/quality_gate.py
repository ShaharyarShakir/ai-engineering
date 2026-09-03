import pandas as pd
import mlflow
from src.utils.pandera_validation import validate_telco_data


class DataQualityGate:
    """
    Hard stop ML pipeline if data is invalid
    """

    def __init__(self, enable_mlflow_logging: bool = True):
        self.enable_mlflow_logging = enable_mlflow_logging

    def run(self, df: pd.DataFrame) -> None:

        print("🚦 Running ML Data Quality Gate...")

        is_valid, failed_cols = validate_telco_data(df)

        # MLflow logging
        if self.enable_mlflow_logging:
            mlflow.log_metric("data_quality_pass", int(is_valid))

            if not is_valid:
                mlflow.log_text(
                    "\n".join(failed_cols),
                    artifact_file="data_quality_failures.txt"
                )

        # HARD STOP
        if not is_valid:
            raise ValueError(
                f"❌ Data quality gate FAILED: {failed_cols}"
            )

        print("✅ QUALITY GATE PASSED")