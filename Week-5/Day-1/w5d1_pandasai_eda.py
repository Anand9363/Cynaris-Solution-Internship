# ============================================================
# Week 5 - Day 1: PandasAI - Natural Language DataFrame Analysis
# Project: E-commerce / Olist Order Items Dataset
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import logging
import os
import sys
import traceback

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION AND ERROR LOGGING
# ============================================================

logging.basicConfig(
    filename="w5d1_pandasai_errors.log",
    level=logging.ERROR,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

print("=" * 60)
print("W5D1 - PANDASAI NATURAL LANGUAGE DATA ANALYSIS")
print("=" * 60)


# ============================================================
# 2. LOAD DATASET
# ============================================================

file_path = r"C:\Users\dkart\Downloads\archive\olist_order_items_dataset.csv"

try:
    df = pd.read_csv(file_path)
    print("\nDataset loaded successfully!")

except Exception as e:
    logging.error("Dataset loading failed: %s", str(e))
    print("Error loading dataset:", e)
    sys.exit()


# ============================================================
# 3. BASIC EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

print("\n--- BASIC EDA ---")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe(include="all"))


# ============================================================
# 4. DATA CLEANING
# ============================================================

print("\n--- DATA CLEANING ---")

# Convert shipping date into datetime
df["shipping_limit_date"] = pd.to_datetime(
    df["shipping_limit_date"],
    errors="coerce"
)

# Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Remove rows with missing important values
df = df.dropna(
    subset=["order_id", "product_id", "seller_id", "price"]
)

# Ensure numeric columns are numeric
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["freight_value"] = pd.to_numeric(
    df["freight_value"], errors="coerce"
)

# Remove invalid price values
df = df.dropna(subset=["price"])
df = df[df["price"] >= 0]

print("\nDataset Shape After Cleaning:")
print(df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())


# ============================================================
# 5. BUSINESS KPI ANALYSIS USING MANUAL PANDAS
# ============================================================

print("\n--- BUSINESS KPI ANALYSIS ---")

total_orders = df["order_id"].nunique()
total_order_items = len(df)
total_products = df["product_id"].nunique()
total_sellers = df["seller_id"].nunique()

total_revenue = df["price"].sum()
total_freight = df["freight_value"].sum()
average_item_price = df["price"].mean()
average_freight = df["freight_value"].mean()

print(f"\nUnique Orders       : {total_orders}")
print(f"Order Items        : {total_order_items}")
print(f"Unique Products    : {total_products}")
print(f"Unique Sellers     : {total_sellers}")
print(f"Total Item Revenue : {total_revenue:.2f}")
print(f"Total Freight      : {total_freight:.2f}")
print(f"Average Item Price : {average_item_price:.2f}")
print(f"Average Freight    : {average_freight:.2f}")


# ============================================================
# 6. SELLER ANALYSIS
# ============================================================

print("\n--- TOP 10 SELLERS BY REVENUE ---")

seller_analysis = (
    df.groupby("seller_id")
      .agg(
          total_items=("order_id", "count"),
          total_orders=("order_id", "nunique"),
          total_revenue=("price", "sum"),
          average_price=("price", "mean"),
          total_freight=("freight_value", "sum")
      )
      .sort_values("total_revenue", ascending=False)
)

print(seller_analysis.head(10))


# ============================================================
# 7. PRODUCT ANALYSIS
# ============================================================

print("\n--- TOP 10 PRODUCTS BY REVENUE ---")

product_analysis = (
    df.groupby("product_id")
      .agg(
          total_items=("order_id", "count"),
          total_revenue=("price", "sum"),
          average_price=("price", "mean"),
          total_freight=("freight_value", "sum")
      )
      .sort_values("total_revenue", ascending=False)
)

print(product_analysis.head(10))


# ============================================================
# 8. SHIPPING DATE ANALYSIS
# ============================================================

print("\n--- SHIPPING DEADLINE ANALYSIS ---")

df["shipping_month"] = df["shipping_limit_date"].dt.to_period("M")

monthly_analysis = (
    df.groupby("shipping_month")
      .agg(
          total_items=("order_id", "count"),
          total_revenue=("price", "sum"),
          total_freight=("freight_value", "sum")
      )
      .sort_index()
)

print(monthly_analysis)


# ============================================================
# 9. VISUALIZATION
# ============================================================

print("\n--- CREATING VISUALIZATIONS ---")

# Top 10 sellers by revenue
top_sellers = seller_analysis.head(10)

plt.figure(figsize=(12, 6))
top_sellers["total_revenue"].plot(kind="bar")
plt.title("Top 10 Sellers by Revenue")
plt.xlabel("Seller ID")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("w5d1_top_sellers.png")
plt.show()


# Monthly shipping deadline item count
plt.figure(figsize=(12, 6))
monthly_analysis["total_items"].plot(kind="line", marker="o")
plt.title("Monthly Order Items Based on Shipping Deadline")
plt.xlabel("Month")
plt.ylabel("Order Items")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("w5d1_monthly_items.png")
plt.show()


# ============================================================
# 10. PANDASAI SETUP
# ============================================================

print("\n--- PANDASAI CONFIGURATION ---")

# Set your OpenAI API key in Windows environment variable.
# Do not hardcode or upload your API key to GitHub.

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    print("\nOPENAI_API_KEY not found.")
    print("PandasAI queries will be skipped.")
    print("Set your API key in PowerShell and rerun the script.")

else:
    try:
        from pandasai import SmartDataframe
        from pandasai.llm import OpenAI

        llm = OpenAI(
            api_token=api_key,
            model="gpt-4o-mini"
        )

        # Create SmartDataframe
        sdf = SmartDataframe(
            df,
            config={
                "llm": llm,
                "verbose": False
            }
        )

        print("PandasAI configured successfully!")

        # ====================================================
        # 11. TEN NATURAL LANGUAGE QUESTIONS
        # ====================================================

        questions = [
            "What is the total revenue from all order items?",
            "What is the total freight value?",
            "How many unique orders are there?",
            "What is the average price of an order item?",
            "Which seller has the highest total revenue?",
            "Show the top 5 sellers by total revenue.",
            "Which product has the highest total revenue?",
            "Show the top 5 products by total revenue.",
            "How many order items are there in each shipping deadline month?",
            "Which seller has the highest number of order items?"
        ]

        ai_results = []

        print("\n--- PANDASAI NATURAL LANGUAGE QUERY RESULTS ---")

        for i, question in enumerate(questions, start=1):

            print(f"\nQuestion {i}: {question}")

            try:
                answer = sdf.chat(question)

                print("PandasAI Answer:")
                print(answer)

                ai_results.append({
                    "question": question,
                    "answer": str(answer),
                    "status": "Success"
                })

            except Exception as e:

                print("Query failed:", e)

                logging.error(
                    "PandasAI query failed | Question: %s | Error: %s",
                    question,
                    str(e)
                )

                ai_results.append({
                    "question": question,
                    "answer": str(e),
                    "status": "Failed"
                })

        # Save AI query results
        ai_results_df = pd.DataFrame(ai_results)

        ai_results_df.to_csv(
            "w5d1_pandasai_query_results.csv",
            index=False
        )

        print("\nAI query results saved successfully!")


        # ====================================================
        # 12. MANUAL PANDAS VS PANDASAI COMPARISON
        # ====================================================

        print("\n--- MANUAL PANDAS VS PANDASAI ---")

        # Question 1: Total revenue
        manual_total_revenue = df["price"].sum()

        ai_total_revenue = sdf.chat(
            "What is the total revenue from all order items? "
            "Calculate the sum of the price column."
        )

        print("\nQuestion 1: What is the total revenue?")

        print("Manual Pandas:", manual_total_revenue)
        print("PandasAI:", ai_total_revenue)


        # Question 2: Highest revenue seller
        manual_top_seller = (
            df.groupby("seller_id")["price"]
              .sum()
              .sort_values(ascending=False)
              .head(1)
        )

        ai_top_seller = sdf.chat(
            "Which seller has the highest total revenue? "
            "Group by seller_id and sum the price."
        )

        print("\nQuestion 2: Which seller has the highest revenue?")

        print("Manual Pandas:")
        print(manual_top_seller)

        print("PandasAI:")
        print(ai_top_seller)


        # Question 3: Top 5 products by revenue
        manual_top_products = (
            df.groupby("product_id")["price"]
              .sum()
              .sort_values(ascending=False)
              .head(5)
        )

        ai_top_products = sdf.chat(
            "Show the top 5 products ranked by total revenue. "
            "Group by product_id and sum the price."
        )

        print("\nQuestion 3: What are the top 5 products by revenue?")

        print("Manual Pandas:")
        print(manual_top_products)

        print("PandasAI:")
        print(ai_top_products)


        # ====================================================
        # 13. ACCURACY VALIDATION
        # ====================================================

        print("\n--- RESULT VALIDATION ---")

        print(
            "Manual total revenue:",
            round(manual_total_revenue, 2)
        )

        print(
            "Compare the AI total revenue with the manual result "
            "to verify correctness."
        )

        print(
            "\nNote: AI answers may have different formatting. "
            "Always validate the underlying numeric results."
        )


    except Exception as e:

        print("\nPandasAI setup or analysis failed!")
        print("Error:", e)

        logging.error(
            "PandasAI setup failed: %s",
            traceback.format_exc()
        )


# ============================================================
# 14. EXPORT ANALYSIS RESULTS
# ============================================================

seller_analysis.to_csv("w5d1_seller_analysis.csv")

product_analysis.head(10).to_csv(
    "w5d1_top_products.csv"
)

monthly_analysis.to_csv(
    "w5d1_monthly_analysis.csv"
)

print("\n" + "=" * 60)
print("W5D1 ANALYSIS COMPLETED")
print("=" * 60)

print("\nFiles generated:")
print("1. w5d1_pandasai_errors.log")
print("2. w5d1_pandasai_query_results.csv (if PandasAI ran)")
print("3. w5d1_seller_analysis.csv")
print("4. w5d1_top_products.csv")
print("5. w5d1_monthly_analysis.csv")
print("6. w5d1_top_sellers.png")
print("7. w5d1_monthly_items.png")