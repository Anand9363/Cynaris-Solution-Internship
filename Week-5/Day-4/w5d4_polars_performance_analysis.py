
# ============================================================
# WEEK 5 - DAY 4
# Polars: High-Performance DataFrame Operations
# Project: EDA on Business Dataset
# Comparison: Pandas vs DuckDB vs Polars
# ============================================================

import pandas as pd
import numpy as np
import polars as pl
import duckdb
import time
import warnings

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------

file_path = r"C:\Users\dkart\Downloads\archive\olist_order_items_dataset.csv"

print("=" * 60)
print("W5D4 - POLARS PERFORMANCE ANALYSIS")
print("=" * 60)

# Pandas
start = time.perf_counter()
df = pd.read_csv(file_path)
pandas_load_time = time.perf_counter() - start

# DuckDB
start = time.perf_counter()
con = duckdb.connect()
con.execute("""
    CREATE TABLE business AS
    SELECT * FROM read_csv_auto(?)
""", [file_path])
duckdb_load_time = time.perf_counter() - start

# Polars
start = time.perf_counter()
pl_df = pl.read_csv(file_path)
polars_load_time = time.perf_counter() - start

print("\nDataset Shape:", df.shape)
print("\nColumns:", df.columns.tolist())

print("\nPandas Loading Time:", round(pandas_load_time, 5))
print("DuckDB Loading Time:", round(duckdb_load_time, 5))
print("Polars Loading Time:", round(polars_load_time, 5))


# ------------------------------------------------------------
# 2. PANDAS OPERATIONS
# ------------------------------------------------------------

def pandas_analysis():

    # Query 1: Total records
    total_records = len(df)

    # Query 2: Total revenue
    total_revenue = df["price"].sum()

    # Query 3: Seller-wise sales
    seller_sales = (
        df.groupby("seller_id")
        .agg(
            total_orders=("order_id", "nunique"),
            total_sales=("price", "sum"),
            average_price=("price", "mean")
        )
        .reset_index()
    )

    # Query 4: Products with price greater than average
    high_price = df[df["price"] > df["price"].mean()]

    # Query 5: Top 10 sellers
    top_sellers = (
        seller_sales
        .sort_values("total_sales", ascending=False)
        .head(10)
    )

    return total_records, total_revenue, seller_sales, high_price, top_sellers


# ------------------------------------------------------------
# 3. DUCKDB SQL OPERATIONS
# ------------------------------------------------------------

def duckdb_analysis():

    # Query 1: Total records
    total_records = con.execute("""
        SELECT COUNT(*) FROM business
    """).fetchone()[0]

    # Query 2: Total revenue
    total_revenue = con.execute("""
        SELECT SUM(price) FROM business
    """).fetchone()[0]

    # Query 3: Seller-wise sales
    seller_sales = con.execute("""
        SELECT
            seller_id,
            COUNT(DISTINCT order_id) AS total_orders,
            SUM(price) AS total_sales,
            AVG(price) AS average_price
        FROM business
        GROUP BY seller_id
    """).df()

    # Query 4: Products with price greater than average
    high_price = con.execute("""
        SELECT *
        FROM business
        WHERE price > (
            SELECT AVG(price) FROM business
        )
    """).df()

    # Query 5: Top 10 sellers
    top_sellers = con.execute("""
        SELECT
            seller_id,
            SUM(price) AS total_sales
        FROM business
        GROUP BY seller_id
        ORDER BY total_sales DESC
        LIMIT 10
    """).df()

    return total_records, total_revenue, seller_sales, high_price, top_sellers


# ------------------------------------------------------------
# 4. POLARS OPERATIONS
# ------------------------------------------------------------

def polars_analysis():

    # Query 1: Total records
    total_records = pl_df.height

    # Query 2: Total revenue
    total_revenue = pl_df.select(
        pl.col("price").sum()
    ).item()

    # Query 3: Seller-wise sales
    seller_sales = (
        pl_df.group_by("seller_id")
        .agg(
            pl.col("order_id").n_unique().alias("total_orders"),
            pl.col("price").sum().alias("total_sales"),
            pl.col("price").mean().alias("average_price")
        )
    )

    # Query 4: Products with price greater than average
    average_price = pl_df.select(
        pl.col("price").mean()
    ).item()

    high_price = pl_df.filter(
        pl.col("price") > average_price
    )

    # Query 5: Top 10 sellers
    top_sellers = (
        seller_sales
        .sort("total_sales", descending=True)
        .head(10)
    )

    return total_records, total_revenue, seller_sales, high_price, top_sellers


# ------------------------------------------------------------
# 5. EXECUTE ALL OPERATIONS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("PANDAS RESULTS")
print("=" * 60)

pandas_results = pandas_analysis()

print("Total Records:", pandas_results[0])
print("Total Revenue:", round(pandas_results[1], 2))
print("\nSeller Sales:")
print(pandas_results[2].head())

print("\nTop 10 Sellers:")
print(pandas_results[4])


print("\n" + "=" * 60)
print("DUCKDB RESULTS")
print("=" * 60)

duckdb_results = duckdb_analysis()

print("Total Records:", duckdb_results[0])
print("Total Revenue:", round(duckdb_results[1], 2))
print("\nSeller Sales:")
print(duckdb_results[2].head())

print("\nTop 10 Sellers:")
print(duckdb_results[4])


print("\n" + "=" * 60)
print("POLARS RESULTS")
print("=" * 60)

polars_results = polars_analysis()

print("Total Records:", polars_results[0])
print("Total Revenue:", round(polars_results[1], 2))
print("\nSeller Sales:")
print(polars_results[2].head())

print("\nTop 10 Sellers:")
print(polars_results[4])


# ------------------------------------------------------------
# 6. BENCHMARK EXECUTION SPEED
# ------------------------------------------------------------

def benchmark(function, repetitions=5):

    times = []

    # First execution: warm-up
    function()

    for _ in range(repetitions):
        start = time.perf_counter()
        function()
        end = time.perf_counter()

        times.append(end - start)

    return sum(times) / len(times)


pandas_time = benchmark(pandas_analysis)
duckdb_time = benchmark(duckdb_analysis)
polars_time = benchmark(polars_analysis)

print("\n" + "=" * 60)
print("PERFORMANCE BENCHMARK")
print("=" * 60)

print("Pandas:", round(pandas_time, 5), "seconds")
print("DuckDB:", round(duckdb_time, 5), "seconds")
print("Polars:", round(polars_time, 5), "seconds")


# ------------------------------------------------------------
# 7. COMPARISON TABLE
# ------------------------------------------------------------

comparison = pd.DataFrame({
    "Criteria": [
        "Data Loading",
        "Query Language",
        "Performance",
        "Memory Usage",
        "Best Use Case"
    ],
    "Pandas": [
        "CSV / Excel",
        "Python API",
        "Good",
        "Can be memory intensive",
        "General Data Analysis"
    ],
    "DuckDB": [
        "CSV / Parquet / SQL",
        "SQL",
        "Excellent for OLAP",
        "Efficient for analytical queries",
        "Analytical SQL"
    ],
    "Polars": [
        "CSV / Parquet",
        "Python API / Expressions",
        "High Performance",
        "Memory efficient",
        "Large DataFrame Operations"
    ]
})

print("\n" + "=" * 60)
print("PANDAS vs DUCKDB vs POLARS")
print("=" * 60)

print(comparison.to_string(index=False))

# Save comparison
comparison.to_csv("w5d4_comparison.csv", index=False)

# Save seller analysis
pandas_results[2].to_csv(
    "w5d4_seller_analysis.csv",
    index=False
)

print("\nFiles saved successfully!")

print("\nW5D4 ANALYSIS COMPLETED!")
