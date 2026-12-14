
# W7D1 - CIA Data Analyst Mode
# Project: EDA on Indian Business Dataset

import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from dotenv import load_dotenv
from pandasai import SmartDataframe
from pandasai_litellm.litellm import LiteLLM

# --------------------------------
# 1. Logging Configuration
# --------------------------------

logging.basicConfig(
    filename="w7d1_errors.log",
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# --------------------------------
# 2. Load Environment Variables
# --------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# --------------------------------
# 3. Load Indian Business Dataset
# --------------------------------

CSV_PATH = r"C:\Users\dkart\Downloads\archive\olist_order_items_dataset.csv"

try:
    df = pd.read_csv(CSV_PATH)

    print("\nDataset Loaded Successfully!")
    print("Shape:", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nFirst 5 Rows:")
    print(df.head())

except Exception as e:
    logging.exception("CSV loading failed")
    raise

# --------------------------------
# 4. Initialize PandasAI
# --------------------------------

llm = LiteLLM(
    model="gemini/gemini-2.5-flash",
    api_key=api_key
)

ai_df = SmartDataframe(
    df,
    config={
        "llm": llm,
        "save_logs": True
    }
)

print("\nPandasAI initialized successfully!")

# --------------------------------
# 5. Natural Language Queries
# --------------------------------

queries = [
    "How many rows are in the dataset?",
    "What are the column names?",
    "Show the first 5 rows",
    "Calculate the total revenue",
    "Calculate the average revenue",
    "Find the top 5 products by sales",
    "Which state has the highest sales?",
    "Show total sales by state",
    "Find the highest profit",
    "Identify missing values in each column"
]

print("\n========== PANDASAI RESULTS ==========")

for i, query in enumerate(queries, start=1):

    print(f"\nQuery {i}: {query}")

    try:
        result = ai_df.chat(query)
        print("Result:", result)

    except Exception as e:
        print("Query failed:", e)
        logging.exception("PandasAI query failed: %s", query)

# --------------------------------
# 6. Manual Pandas Comparison
# --------------------------------

print("\n========== MANUAL PANDAS ANALYSIS ==========")

# Change these column names if your CSV uses different names.

comparison_results = {}

try:
    if "Revenue" in df.columns:
        comparison_results["Total Revenue"] = df["Revenue"].sum()
        print("Total Revenue:", comparison_results["Total Revenue"])

        comparison_results["Average Revenue"] = df["Revenue"].mean()
        print("Average Revenue:", comparison_results["Average Revenue"])

    elif "Sales" in df.columns:
        comparison_results["Total Sales"] = df["Sales"].sum()
        print("Total Sales:", comparison_results["Total Sales"])

        comparison_results["Average Sales"] = df["Sales"].mean()
        print("Average Sales:", comparison_results["Average Sales"])

    else:
        print("Revenue/Sales column not found. Check dataset columns.")

    if "Sales" in df.columns and "State" in df.columns:
        state_sales = df.groupby("State")["Sales"].sum()
        print("\nState-wise Sales:")
        print(state_sales)

except Exception as e:
    logging.exception("Manual Pandas comparison failed")
    print("Comparison failed:", e)

# --------------------------------
# 7. Dataset Summary
# --------------------------------

print("\n========== DATASET SUMMARY ==========")
print(df.describe(include="all"))
print("\nMissing Values:")
print(df.isnull().sum())

print("\nW7D1 Analysis Completed!")
