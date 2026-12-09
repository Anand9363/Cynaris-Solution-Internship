
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sqlite3
import os
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# W6D3 - APACHE SUPERSET BI DASHBOARD
# Project: Olist Business Dataset
# ==========================================

# 1. Create output folder
OUTPUT_DIR = "w6d3_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Load dataset
file_path = r"C:\Users\dkart\Downloads\archive\olist_order_items_dataset.csv"

df = pd.read_csv(file_path)

print("=" * 55)
print("W6D3 - APACHE SUPERSET BI ANALYSIS")
print("=" * 55)

print("\nDataset Shape:", df.shape)
print("\nColumns:", df.columns.tolist())

# 3. Data cleaning
df.drop_duplicates(inplace=True)

df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["freight_value"] = pd.to_numeric(
    df["freight_value"], errors="coerce"
)

df["shipping_limit_date"] = pd.to_datetime(
    df["shipping_limit_date"], errors="coerce"
)

df.dropna(
    subset=["order_id", "seller_id", "price"],
    inplace=True
)

df = df[df["price"] >= 0]

# 4. Create revenue column
df["revenue"] = df["price"]

# 5. Business KPIs
total_revenue = df["revenue"].sum()
total_orders = df["order_id"].nunique()
products_sold = len(df)
active_sellers = df["seller_id"].nunique()
average_order_value = total_revenue / total_orders

print("\n========== BUSINESS KPIs ==========")
print(f"Total Revenue       : {total_revenue:,.2f}")
print(f"Total Orders        : {total_orders:,}")
print(f"Products Sold       : {products_sold:,}")
print(f"Active Sellers      : {active_sellers:,}")
print(f"Average Order Value : {average_order_value:,.2f}")

# 6. Bar Chart - Top 10 Sellers
seller_revenue = (
    df.groupby("seller_id")["revenue"]
    .sum()
    .sort_values(ascending=False)
)

top_sellers = seller_revenue.head(10).reset_index()

plt.figure(figsize=(12, 6))
plt.bar(
    top_sellers["seller_id"].astype(str),
    top_sellers["revenue"]
)
plt.title("Top 10 Sellers by Revenue")
plt.xlabel("Seller ID")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/bar_top_sellers.png")
plt.close()

# 7. Line Chart - Monthly Shipping Deadline Revenue
monthly_revenue = (
    df.dropna(subset=["shipping_limit_date"])
    .assign(
        month=lambda x: x["shipping_limit_date"].dt.to_period("M").astype(str)
    )
    .groupby("month")["revenue"]
    .sum()
    .reset_index()
)

plt.figure(figsize=(12, 6))
plt.plot(
    monthly_revenue["month"],
    monthly_revenue["revenue"],
    marker="o"
)
plt.title("Monthly Revenue by Shipping Deadline Month")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/line_monthly_revenue.png")
plt.close()

# 8. Pie Chart - Top 5 Sellers vs Others
top5 = seller_revenue.head(5)
other_revenue = seller_revenue.iloc[5:].sum()

pie_data = pd.concat([
    top5,
    pd.Series({"Other Sellers": other_revenue})
])

plt.figure(figsize=(8, 8))
plt.pie(
    pie_data.values,
    labels=pie_data.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Revenue Distribution - Top 5 Sellers vs Others")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/pie_seller_revenue.png")
plt.close()

# 9. Metric Chart - KPI summary
kpi_data = pd.DataFrame({
    "metric": [
        "Total Revenue",
        "Total Orders",
        "Products Sold",
        "Active Sellers",
        "Average Order Value"
    ],
    "value": [
        total_revenue,
        total_orders,
        products_sold,
        active_sellers,
        average_order_value
    ]
})

# 10. Table Chart - Top Sellers
seller_table = (
    df.groupby("seller_id")
    .agg(
        total_revenue=("revenue", "sum"),
        products_sold=("order_item_id", "count"),
        total_orders=("order_id", "nunique")
    )
    .sort_values("total_revenue", ascending=False)
    .reset_index()
)

# 11. Export SQL-ready CSV files
df.to_csv(f"{OUTPUT_DIR}/cleaned_order_items.csv", index=False)

top_sellers.to_csv(
    f"{OUTPUT_DIR}/top_sellers.csv", index=False
)

monthly_revenue.to_csv(
    f"{OUTPUT_DIR}/monthly_revenue.csv", index=False
)

pie_data.rename("revenue").to_csv(
    f"{OUTPUT_DIR}/seller_distribution.csv"
)

kpi_data.to_csv(
    f"{OUTPUT_DIR}/kpi_summary.csv", index=False
)

seller_table.to_csv(
    f"{OUTPUT_DIR}/seller_performance.csv", index=False
)

# 12. Create SQLite database
db_path = f"{OUTPUT_DIR}/olist_superset.db"

with sqlite3.connect(db_path) as conn:

    df.to_sql(
        "order_items",
        conn,
        if_exists="replace",
        index=False
    )

    seller_table.to_sql(
        "seller_performance",
        conn,
        if_exists="replace",
        index=False
    )

    monthly_revenue.to_sql(
        "monthly_revenue",
        conn,
        if_exists="replace",
        index=False
    )

    kpi_data.to_sql(
        "kpi_summary",
        conn,
        if_exists="replace",
        index=False
    )

    # 13. Execute SQL query
    sql_query = """
    SELECT
        seller_id,
        SUM(revenue) AS total_revenue,
        COUNT(*) AS products_sold,
        COUNT(DISTINCT order_id) AS total_orders
    FROM order_items
    GROUP BY seller_id
    ORDER BY total_revenue DESC
    LIMIT 10;
    """

    sql_result = pd.read_sql_query(sql_query, conn)

    print("\n========== SQL QUERY RESULTS ==========")
    print(sql_result)

    sql_result.to_csv(
        f"{OUTPUT_DIR}/sql_top_sellers.csv",
        index=False
    )

print("\n========== COMPLETED ==========")
print("Five dashboard components prepared:")
print("1. Bar Chart")
print("2. Line Chart")
print("3. Pie Chart")
print("4. Metric Chart")
print("5. Table Chart")

print("\nOutput folder:", OUTPUT_DIR)
print("SQLite Database:", db_path)
print("\nW6D3 Analysis Completed Successfully!")
