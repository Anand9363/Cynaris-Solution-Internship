
# ============================================================
# W9D5 - TRACKED DA EXPERIMENT PIPELINE
# Project: EDA on Indian Business Dataset
# ============================================================

# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mlflow
import os
import warnings

warnings.filterwarnings("ignore")


# STEP 2: CONFIGURATION

DATASET_PATH = r"C:\Users\dkart\Downloads\archive\olist_order_items_dataset.csv"

OUTPUT_DIR = "w9d5_outputs"

EXPERIMENT_NAME = "Indian_Business_EDA"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# STEP 3: LOAD DATASET

df = pd.read_csv(DATASET_PATH)

print("DATASET LOADED SUCCESSFULLY")
print("=" * 50)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe(include="all"))


# STEP 4: INITIAL DATA EXPLORATION

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nUNIQUE VALUES:")
print(df.nunique())


# STEP 5: DATA QUALITY ANALYSIS

total_rows = len(df)
total_columns = len(df.columns)

missing_values = int(df.isnull().sum().sum())
duplicate_rows = int(df.duplicated().sum())

total_cells = total_rows * total_columns

missing_percentage = (
    (missing_values / total_cells) * 100
    if total_cells > 0 else 0
)

duplicate_percentage = (
    (duplicate_rows / total_rows) * 100
    if total_rows > 0 else 0
)

print("\nDATA QUALITY REPORT")
print("=" * 50)

print("Total Rows:", total_rows)
print("Total Columns:", total_columns)
print("Missing Values:", missing_values)
print("Missing Percentage:", round(missing_percentage, 2))
print("Duplicate Rows:", duplicate_rows)
print("Duplicate Percentage:", round(duplicate_percentage, 2))


# STEP 6: DATA CLEANING
df_clean = df.drop_duplicates().copy()

numeric_columns = df_clean.select_dtypes(
    include=np.number
).columns.tolist()

categorical_columns = df_clean.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

for column in numeric_columns:
    median_value = df_clean[column].median()
    df_clean[column] = df_clean[column].fillna(
        median_value if pd.notna(median_value) else 0
    )

for column in categorical_columns:
    mode_values = df_clean[column].mode()
    fill_value = mode_values.iloc[0] if not mode_values.empty else "Unknown"
    df_clean[column] = df_clean[column].fillna(fill_value)

print("Data cleaning completed!")
print("Remaining missing values:", df_clean.isnull().sum().sum())

# STEP 7: NUMERICAL ANALYSIS

print("\nNUMERICAL DATA ANALYSIS")
print("=" * 50)

if numeric_columns:

    numerical_summary = df_clean[numeric_columns].describe()

    print(numerical_summary)

    numerical_summary.to_csv(
        os.path.join(OUTPUT_DIR, "numerical_summary.csv")
    )

else:

    print("No numerical columns available.")


# STEP 8: CATEGORICAL ANALYSIS

print("\nCATEGORICAL DATA ANALYSIS")
print("=" * 50)

for column in categorical_columns:

    print("\nColumn:", column)

    print(df_clean[column].value_counts().head(10))


# STEP 9: OUTLIER DETECTION USING IQR

outlier_results = []

for column in numeric_columns:

    Q1 = df_clean[column].quantile(0.25)
    Q3 = df_clean[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = (
        (df_clean[column] < lower_limit) |
        (df_clean[column] > upper_limit)
    ).sum()

    outlier_results.append({
        "Column": column,
        "Lower Limit": lower_limit,
        "Upper Limit": upper_limit,
        "Outlier Count": int(outliers)
    })

    print(
        column,
        "Outliers:",
        int(outliers)
    )

outlier_df = pd.DataFrame(outlier_results)

outlier_df.to_csv(
    os.path.join(OUTPUT_DIR, "outlier_report.csv"),
    index=False
)


# STEP 10: VISUALIZATION - MISSING VALUES

plt.figure(figsize=(10, 5))

df.isnull().sum().plot(kind="bar")

plt.title("Missing Values Analysis")
plt.xlabel("Columns")
plt.ylabel("Missing Values")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "missing_values.png")
)

plt.show()
plt.close()


# STEP 11: VISUALIZATION - NUMERICAL DISTRIBUTION

if numeric_columns:

    for column in numeric_columns[:5]:

        plt.figure(figsize=(8, 5))

        df_clean[column].plot(
            kind="hist",
            bins=20,
            edgecolor="black"
        )

        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")

        plt.tight_layout()

        safe_name = "".join(
            c if c.isalnum() else "_"
            for c in column
        )

        plt.savefig(
            os.path.join(
                OUTPUT_DIR,
                f"distribution_{safe_name}.png"
            )
        )

        plt.show()
        plt.close()


# STEP 12: VISUALIZATION - CORRELATION HEATMAP

if len(numeric_columns) >= 2:

    correlation = df_clean[numeric_columns].corr()

    plt.figure(figsize=(10, 7))

    plt.imshow(
        correlation,
        cmap="coolwarm",
        aspect="auto",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(label="Correlation")

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Numerical Feature Correlation")

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
    )

    plt.show()
    plt.close()


# STEP 13: VISUALIZATION - CATEGORICAL DISTRIBUTION

if categorical_columns:

    column = categorical_columns[0]

    top_categories = (
        df_clean[column]
        .value_counts()
        .head(10)
    )

    plt.figure(figsize=(10, 5))

    top_categories.plot(kind="bar")

    plt.title(f"Top Categories in {column}")
    plt.xlabel(column)
    plt.ylabel("Count")

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "category_distribution.png")
    )

    plt.show()
    plt.close()


# STEP 14: SAVE CLEANED DATASET

cleaned_file = os.path.join(
    OUTPUT_DIR,
    "cleaned_indian_business_dataset.csv"
)

df_clean.to_csv(cleaned_file, index=False)

print("\nCleaned Dataset Saved Successfully")


# STEP 15: CREATE BUSINESS INSIGHTS

insights = []

insights.append(
    f"Dataset contains {total_rows} original records "
    f"and {total_columns} columns."
)

insights.append(
    f"Missing values found: {missing_values}."
)

insights.append(
    f"Duplicate records found: {duplicate_rows}."
)

insights.append(
    f"Records after duplicate removal: {len(df_clean)}."
)

if numeric_columns:

    for column in numeric_columns:

        mean_value = df_clean[column].mean()

        insights.append(
            f"Average {column}: {mean_value:.2f}"
        )

if categorical_columns:

    column = categorical_columns[0]

    top_category = df_clean[column].mode()

    if not top_category.empty:

        insights.append(
            f"Most frequent category in {column}: "
            f"{top_category.iloc[0]}"
        )


insights_file = os.path.join(
    OUTPUT_DIR,
    "business_insights.txt"
)

with open(insights_file, "w", encoding="utf-8") as file:

    for insight in insights:

        file.write(insight + "\n")

print("\nBUSINESS INSIGHTS")

for insight in insights:
    print("-", insight)


# STEP 16: MLflow EXPERIMENT SETUP

mlflow.set_experiment(EXPERIMENT_NAME)


# STEP 17: TRACK EXPERIMENT

with mlflow.start_run(
    run_name="Indian_Business_EDA_Run_01"
):

    # Log parameters

    mlflow.log_param(
        "dataset_name",
        os.path.basename(DATASET_PATH)
    )

    mlflow.log_param(
        "cleaning_method",
        "Median and Mode Imputation"
    )

    mlflow.log_param(
        "duplicate_handling",
        "Drop Duplicates"
    )

    mlflow.log_param(
        "outlier_method",
        "IQR Method"
    )

    mlflow.log_param(
        "visualization_method",
        "Matplotlib"
    )

    # Log dataset metrics

    mlflow.log_metric("original_rows", total_rows)

    mlflow.log_metric("total_columns", total_columns)

    mlflow.log_metric("missing_values", missing_values)

    mlflow.log_metric("missing_percentage", missing_percentage)

    mlflow.log_metric("duplicate_rows", duplicate_rows)

    mlflow.log_metric("cleaned_rows", len(df_clean))

    mlflow.log_metric(
        "remaining_missing_values",
        int(df_clean.isnull().sum().sum())
    )

    mlflow.log_metric(
        "total_outliers",
        int(outlier_df["Outlier Count"].sum())
    )

    # Log numerical metrics

    for column in numeric_columns:

        mlflow.log_metric(
            f"mean_{column}",
            float(df_clean[column].mean())
        )

    # Log artifacts

    mlflow.log_artifacts(
        OUTPUT_DIR,
        artifact_path="eda_outputs"
    )

    # Add tags

    mlflow.set_tag(
        "project",
        "Indian Business Dataset EDA"
    )

    mlflow.set_tag(
        "task",
        "W9D5 Tracked DA Experiment Pipeline"
    )

    mlflow.set_tag(
        "internship",
        "Data Analyst Intern"
    )

    print("\nMLFLOW EXPERIMENT TRACKED SUCCESSFULLY!")


# STEP 18: FINAL PROJECT SUMMARY

print("\n" + "=" * 60)

print("W9D5 PROJECT COMPLETED")

print("=" * 60)

print("Project: Tracked DA Experiment Pipeline")

print("Dataset: Indian Business Dataset")

print("Original Records:", total_rows)

print("Cleaned Records:", len(df_clean))

print("Columns:", total_columns)

print("Missing Values:", missing_values)

print("Duplicate Records:", duplicate_rows)

print("Numerical Columns:", len(numeric_columns))

print("Categorical Columns:", len(categorical_columns))

print("Output Folder:", OUTPUT_DIR)

print("\nMLflow Tracking: Completed")

print("Artifacts: Saved")

print("EDA Analysis: Completed")

print("\nRun 'mlflow ui' in the terminal to view experiments.")

