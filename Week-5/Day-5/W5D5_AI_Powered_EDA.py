
# ============================================================
# W5D5 - AI-POWERED EDA ON INDIAN BUSINESS DATASET
# Cynaris Solutions - Data Analyst Internship
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# ------------------------------------------------------------
# 1. LOAD DATASETS
# ------------------------------------------------------------

# Update this folder path to your actual dataset location
DATA_PATH = r"C:\Users\dkart\Downloads"

journey = pd.read_csv(
    os.path.join(DATA_PATH, "da_journey_records (1).csv")
)

supplier = pd.read_csv(
    os.path.join(DATA_PATH, "da_ridership_summary (1).csv")
)

routes = pd.read_csv(
    os.path.join(DATA_PATH, "da_bus_routes (1).csv")
)

print("=" * 60)
print("W5D5 - AI POWERED EDA")
print("=" * 60)

# ------------------------------------------------------------
# 2. BASIC DATASET INFORMATION
# ------------------------------------------------------------

datasets = {
    "Journey Records": journey,
    "Supplier Summary": supplier,
    "Bus Routes": routes
}

for name, df in datasets.items():

    print("\nDataset:", name)
    print("-" * 50)

    print("Shape:", df.shape)
    print("\nFirst 5 Rows:")
    print(df.head())

    print("\nData Types:")
    print(df.dtypes)

    print("\nStatistical Summary:")
    print(df.describe(include="all"))


# ------------------------------------------------------------
# 3. DATA QUALITY CHECK
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DATA QUALITY CHECK")
print("=" * 60)

for name, df in datasets.items():

    print("\nDataset:", name)

    print("Missing Values:")
    print(df.isnull().sum())

    print("Duplicate Rows:", df.duplicated().sum())


# ------------------------------------------------------------
# 4. DATA CLEANING
# ------------------------------------------------------------

# Remove duplicate rows
journey = journey.drop_duplicates()
supplier = supplier.drop_duplicates()
routes = routes.drop_duplicates()

# Convert date columns into datetime format
date_columns = [
    "order_date",
    "committed_delivery_date",
    "actual_delivery_date"
]

for col in date_columns:
    journey[col] = pd.to_datetime(journey[col], errors="coerce")

# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(journey.isnull().sum())


# ------------------------------------------------------------
# 5. FEATURE ENGINEERING
# ------------------------------------------------------------

# Calculate order value
journey["order_value"] = (
    journey["quantity_ordered"] * journey["unit_price"]
)

# Calculate quantity difference
journey["quantity_difference"] = (
    journey["quantity_ordered"] -
    journey["quantity_delivered"]
)

# Extract month
journey["month"] = journey["order_date"].dt.month_name()

# Merge journey records with route information
business_data = pd.merge(
    journey,
    routes,
    on=["route_id", "supplier_id"],
    how="left"
)

print("\nMerged Business Dataset Shape:", business_data.shape)


# ------------------------------------------------------------
# 6. KEY BUSINESS KPIs
# ------------------------------------------------------------

total_orders = len(journey)

total_order_value = journey["order_value"].sum()

total_quantity = journey["quantity_ordered"].sum()

delivered_quantity = journey["quantity_delivered"].sum()

otif_rate = journey["otif"].mean() * 100

on_time_rate = journey["is_on_time"].mean() * 100

in_full_rate = journey["is_in_full"].mean() * 100

average_lead_time = journey["lead_time_days"].mean()

average_defect_rate = journey["defect_rate"].mean()

print("\n" + "=" * 60)
print("BUSINESS KPI ANALYSIS")
print("=" * 60)

print("Total Orders:", total_orders)

print("Total Order Value: Rs.",
      round(total_order_value, 2))

print("Total Quantity Ordered:", total_quantity)

print("Total Quantity Delivered:", delivered_quantity)

print("OTIF Rate:", round(otif_rate, 2), "%")

print("On-Time Delivery Rate:",
      round(on_time_rate, 2), "%")

print("In-Full Delivery Rate:",
      round(in_full_rate, 2), "%")

print("Average Lead Time:",
      round(average_lead_time, 2), "days")

print("Average Defect Rate:",
      round(average_defect_rate, 2), "%")


# ------------------------------------------------------------
# 7. SUPPLIER PERFORMANCE ANALYSIS
# ------------------------------------------------------------

supplier_performance = journey.groupby(
    "supplier_id"
).agg(
    total_orders=("po_number", "count"),
    total_order_value=("order_value", "sum"),
    average_otif=("otif", "mean"),
    average_lead_time=("lead_time_days", "mean"),
    average_defect_rate=("defect_rate", "mean")
).reset_index()

supplier_performance["average_otif"] *= 100

print("\nSUPPLIER PERFORMANCE:")
print(supplier_performance.round(2))

# Best performing supplier
best_supplier = supplier_performance.loc[
    supplier_performance["average_otif"].idxmax()
]

print("\nBest Supplier:", best_supplier["supplier_id"])

# Lowest performing supplier
worst_supplier = supplier_performance.loc[
    supplier_performance["average_otif"].idxmin()
]

print("Supplier Requiring Improvement:",
      worst_supplier["supplier_id"])


# ------------------------------------------------------------
# 8. PRODUCT CATEGORY ANALYSIS
# ------------------------------------------------------------

category_analysis = journey.groupby(
    "product_category"
).agg(
    total_orders=("po_number", "count"),
    total_revenue=("order_value", "sum"),
    average_otif=("otif", "mean"),
    average_defect_rate=("defect_rate", "mean")
).reset_index()

category_analysis["average_otif"] *= 100

print("\nPRODUCT CATEGORY ANALYSIS:")
print(category_analysis.round(2))


# ------------------------------------------------------------
# 9. ROUTE PERFORMANCE ANALYSIS
# ------------------------------------------------------------

route_analysis = business_data.groupby(
    ["route_id", "route_name"]
).agg(
    total_orders=("po_number", "count"),
    average_lead_time=("lead_time_days", "mean"),
    average_variance=("variance_days", "mean"),
    average_otif=("otif", "mean")
).reset_index()

route_analysis["average_otif"] *= 100

print("\nROUTE PERFORMANCE:")
print(route_analysis.round(2))


# ------------------------------------------------------------
# 10. MONTHLY PERFORMANCE ANALYSIS
# ------------------------------------------------------------

monthly_analysis = supplier.groupby(
    "month_year"
).agg(
    total_shipments=("total_shipments", "sum"),
    total_otif=("otif_count", "sum"),
    average_defect_rate=("defect_rate", "mean")
).reset_index()

monthly_analysis["otif_rate"] = (
    monthly_analysis["total_otif"] /
    monthly_analysis["total_shipments"] * 100
)

print("\nMONTHLY PERFORMANCE:")
print(monthly_analysis.round(2))


# ------------------------------------------------------------
# 11. DATA VISUALIZATION
# ------------------------------------------------------------

# Chart 1 - Supplier OTIF Performance

plt.figure(figsize=(10, 5))

sns.barplot(
    data=supplier_performance,
    x="supplier_id",
    y="average_otif"
)

plt.title("Supplier OTIF Performance")
plt.xlabel("Supplier ID")
plt.ylabel("OTIF Rate (%)")
plt.tight_layout()
plt.savefig("supplier_otif.png")
plt.show()


# Chart 2 - Product Category Revenue

plt.figure(figsize=(10, 5))

sns.barplot(
    data=category_analysis,
    x="product_category",
    y="total_revenue"
)

plt.title("Revenue by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Revenue (Rs.)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("category_revenue.png")
plt.show()


# Chart 3 - Defect Rate by Category

plt.figure(figsize=(10, 5))

sns.barplot(
    data=category_analysis,
    x="product_category",
    y="average_defect_rate"
)

plt.title("Average Defect Rate by Category")
plt.xlabel("Product Category")
plt.ylabel("Defect Rate (%)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("category_defects.png")
plt.show()


# Chart 4 - Monthly OTIF Trend

plt.figure(figsize=(12, 5))

sns.lineplot(
    data=monthly_analysis,
    x="month_year",
    y="otif_rate",
    marker="o"
)

plt.title("Monthly Supplier OTIF Trend")
plt.xlabel("Month")
plt.ylabel("OTIF Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("monthly_otif.png")
plt.show()


# Chart 5 - Lead Time Distribution

plt.figure(figsize=(8, 5))

sns.histplot(
    data=journey,
    x="lead_time_days",
    bins=10,
    kde=True
)

plt.title("Delivery Lead Time Distribution")
plt.xlabel("Lead Time (Days)")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.savefig("lead_time_distribution.png")
plt.show()


# ------------------------------------------------------------
# 12. AUTOMATED BUSINESS INSIGHTS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("AUTOMATED BUSINESS INSIGHTS")
print("=" * 60)

print(
    f"1. Overall journey-level OTIF rate is {otif_rate:.2f}%."
)

print(
    f"2. Average delivery lead time is "
    f"{average_lead_time:.2f} days."
)

print(
    f"3. Average defect rate is "
    f"{average_defect_rate:.2f}%."
)

print(
    f"4. Best supplier based on journey-level OTIF is "
    f"{best_supplier['supplier_id']}."
)

print(
    f"5. Supplier requiring improvement based on OTIF is "
    f"{worst_supplier['supplier_id']}."
)

highest_revenue_category = category_analysis.loc[
    category_analysis["total_revenue"].idxmax()
]

print(
    f"6. Highest revenue category is "
    f"{highest_revenue_category['product_category']}."
)


# ------------------------------------------------------------
# 13. SAVE EDA OUTPUTS
# ------------------------------------------------------------

supplier_performance.to_csv(
    "supplier_performance.csv", index=False
)

category_analysis.to_csv(
    "category_analysis.csv", index=False
)

route_analysis.to_csv(
    "route_analysis.csv", index=False
)

monthly_analysis.to_csv(
    "monthly_analysis.csv", index=False
)

business_data.to_csv(
    "cleaned_business_data.csv", index=False
)

print("\nAll EDA reports and visualizations saved successfully!")

print("\nW5D5 PROJECT COMPLETED!")
