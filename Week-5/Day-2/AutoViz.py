
# ============================================================
# Week 5 - Day 2: AutoViz & SweetViz Automated EDA
# Project: EDA on Indian Business Dataset / Olist Dataset
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import os

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. Load Dataset
# ------------------------------------------------------------

df = pd.read_csv(
    r"C:\Users\dkart\Downloads\archive\olist_order_items_dataset.csv"
)

print("=" * 60)
print("AUTOMATED EDA - WEEK 5 DAY 2")
print("=" * 60)

print("\nDataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())


# ------------------------------------------------------------
# 2. Create Output Folder
# ------------------------------------------------------------

output_folder = "W5D2_Automated_EDA_Reports"
os.makedirs(output_folder, exist_ok=True)


# ------------------------------------------------------------
# 3. Basic Business Insights
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("BASIC BUSINESS INSIGHTS")
print("=" * 60)

if "price" in df.columns:

    total_revenue = df["price"].sum()
    average_price = df["price"].mean()
    highest_price = df["price"].max()

    print(f"\nTotal Sales Value: {total_revenue:,.2f}")
    print(f"Average Product Price: {average_price:,.2f}")
    print(f"Highest Product Price: {highest_price:,.2f}")

if "seller_id" in df.columns:

    total_sellers = df["seller_id"].nunique()

    print(f"Unique Sellers: {total_sellers:,}")

if "freight_value" in df.columns and "price" in df.columns:

    total_freight = df["freight_value"].sum()
    freight_percentage = (
        total_freight / total_revenue * 100
        if total_revenue != 0 else 0
    )

    print(f"Total Freight Value: {total_freight:,.2f}")
    print(f"Freight as % of Sales: {freight_percentage:.2f}%")


# ------------------------------------------------------------
# 4. AutoViz - Automated Visualization
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("GENERATING AUTOVIZ REPORT")
print("=" * 60)

try:

    from autoviz.AutoViz_Class import AutoViz_Class

    AV = AutoViz_Class()

    autoviz_report = AV.AutoViz(
        filename="",
        dfte=df,
        depVar="",
        verbose=2,
        chart_format="html",
        max_rows_analyzed=150000,
        max_cols_analyzed=30
    )

    print("\nAutoViz analysis completed successfully!")

except Exception as e:

    print("\nAutoViz Error:", e)
    print("Check the installation or dependency versions.")


# ------------------------------------------------------------
# 5. SweetViz - Automated EDA HTML Report
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("GENERATING SWEETVIZ REPORT")
print("=" * 60)

try:

    import sweetviz as sv

    report = sv.analyze(df)

    sweetviz_file = os.path.join(
        output_folder,
        "SweetViz_EDA_Report.html"
    )

    report.show_html(
        filepath=sweetviz_file,
        open_browser=False
    )

    print("\nSweetViz report generated successfully!")
    print("Report Location:", sweetviz_file)

except Exception as e:

    print("\nSweetViz Error:", e)
    print("Check the installation or dependency versions.")


# ------------------------------------------------------------
# 6. Compare Both Tools
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("AUTOVIZ VS SWEETVIZ")
print("=" * 60)

comparison = pd.DataFrame({
    "Tool": ["AutoViz", "SweetViz"],
    "Purpose": [
        "Automated visualization",
        "Detailed automated EDA report"
    ],
    "Output": [
        "Charts and visual analysis",
        "Interactive HTML report"
    ],
    "Best_For": [
        "Quick exploration",
        "Detailed analysis and sharing"
    ]
})

print(comparison)


# ------------------------------------------------------------
# 7. Final Summary
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("EDA COMPLETED")
print("=" * 60)

print("Dataset Rows:", df.shape[0])
print("Dataset Columns:", df.shape[1])
print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Rows:", df.duplicated().sum())

print("\nReports generated:")
print("1. AutoViz visualizations")
print("2. SweetViz HTML report")

print("\nWeek 5 Day 2 Automated EDA Completed!")
