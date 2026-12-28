
import pandas as pd
import numpy as np
import mlflow
import time
import os

from pathlib import Path

# --------------------------------
# Step 1: Configure MLflow
# --------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("Indian_Business_EDA")
print("MLflow Tracking Started Successfully!")


# --------------------------------
# Step 2: Dataset location
# --------------------------------

DATA_PATH = Path("data")

files = {
    "journey_records": "da_journey_records (1).csv",
    "ridership_summary": "da_ridership_summary (1).csv",
    "bus_routes": "da_bus_routes (1).csv"
}

# --------------------------------
# Step 3: Load and track datasets
# --------------------------------

for name, filename in files.items():

    file_path = DATA_PATH / filename

    if not file_path.exists():
        print(f"File not found: {file_path}")
        continue

    df = pd.read_csv(file_path)

    print("\nDataset:", name)
    print("Shape:", df.shape)

    with mlflow.start_run(run_name=name):

        start_time = time.time()

        # Data quality analysis
        rows = df.shape[0]
        columns = df.shape[1]

        missing_values = int(df.isnull().sum().sum())

        duplicate_rows = int(df.duplicated().sum())

        numeric_columns = len(
            df.select_dtypes(include=np.number).columns
        )

        processing_time = time.time() - start_time

        # Log parameters
        mlflow.log_param("dataset_name", name)
        mlflow.log_param("total_columns", columns)

        # Log metrics
        mlflow.log_metric("total_rows", rows)
        mlflow.log_metric("missing_values", missing_values)
        mlflow.log_metric("duplicate_rows", duplicate_rows)
        mlflow.log_metric("numeric_columns", numeric_columns)
        mlflow.log_metric("processing_time", processing_time)

        # Create EDA report
        report = pd.DataFrame({
            "Metric": [
                "Total Rows",
                "Total Columns",
                "Missing Values",
                "Duplicate Rows",
                "Numeric Columns"
            ],
            "Value": [
                rows,
                columns,
                missing_values,
                duplicate_rows,
                numeric_columns
            ]
        })

        # Save report
        os.makedirs("outputs", exist_ok=True)

        report_file = f"outputs/{name}_eda_report.csv"

        report.to_csv(report_file, index=False)

        # Log artifact
        mlflow.log_artifact(report_file)

        print("Experiment logged successfully!")

# --------------------------------
# Step 4: Display experiment results
# --------------------------------

runs = mlflow.search_runs(
    experiment_names=["Indian_Business_EDA"]
)

print("\nMLflow Experiment Results")

print(
    runs[
        [
            "run_id",
            "params.dataset_name",
            "metrics.total_rows",
            "metrics.missing_values",
            "metrics.duplicate_rows"
        ]
    ]
)

print("\nAll Experiments Completed!")
