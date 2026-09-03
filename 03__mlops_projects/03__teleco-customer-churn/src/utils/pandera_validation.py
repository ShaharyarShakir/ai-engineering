from typing import Tuple, List
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import DataFrameSchema, Column, Check


# =========================
# TELCO SCHEMA
# =========================
telco_schema = DataFrameSchema(
    {
        "customerID": Column(str, Check.str_length(min_value=1), nullable=False),

        "gender": Column(str, Check.isin(["Male", "Female"])),

        "Partner": Column(str, Check.isin(["Yes", "No"])),
        "Dependents": Column(str, Check.isin(["Yes", "No"])),

        "PhoneService": Column(str, Check.isin(["Yes", "No"])),

        "InternetService": Column(str, Check.isin(["DSL", "Fiber optic", "No"])),

        "Contract": Column(str, Check.isin(["Month-to-month", "One year", "Two year"])),

        "tenure": Column(float, [Check.ge(0), Check.le(120)]),

        "MonthlyCharges": Column(float, [Check.ge(0), Check.le(200)]),

        "TotalCharges": Column(float, [Check.ge(0)], nullable=True),
    },
    strict=False,
    coerce=True,
)


# =========================
# VALIDATOR
# =========================
def validate_telco_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Hard validation gate using Pandera (fast, production-safe)
    """

    print("🔍 Running Pandera validation...")

    df_val = df.copy()
    if "TotalCharges" in df_val.columns:
        df_val["TotalCharges"] = pd.to_numeric(df_val["TotalCharges"], errors="coerce")

    try:
        telco_schema.validate(df_val, lazy=True)
        print("✅ Data validation PASSED")
        return True, []

    except pa.errors.SchemaErrors as e:

        failure_df = e.failure_cases

        failed_columns = (
            failure_df["column"]
            .dropna()
            .unique()
            .tolist()
        )

        print("❌ Data validation FAILED")
        print("Broken columns:", failed_columns)

        return False, failed_columns