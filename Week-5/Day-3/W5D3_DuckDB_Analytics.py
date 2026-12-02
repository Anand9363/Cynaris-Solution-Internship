
# ============================================================
# CYNARIS SOLUTIONS - DATA ANALYST INTERNSHIP
# WEEK 5 - DAY 3
# Topic: DuckDB - In-Process SQL Analytics on Large Files
# Project: EDA on Business Dataset
# Comparison: Pandas vs DuckDB vs Polars
# ============================================================

import pandas as pd
import numpy as np
import duckdb
import polars as pl
import time
import warnings

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

file_path = r"C:\Users\dkart\Downloads\archive\olist_order_items_dataset.csv"

print("=" * 70)
print("WEEK 5 DAY 3 - DUCKDB ANALYTICS")
print("=" * 70)


# ============================================================
# 2. LOAD DATASET USING PANDAS
# ============================================================

print("\n[1] LOADING DATASET")

start = time.perf_counter()

df = pd.read_csv(file_path)

pandas_load_time = time.perf_counter() - start

print("\nPandas Dataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())


# ============================================================
# 3. LOAD DATASET USING POLARS
# ============================================================

start = time.perf_counter()

pl_df = pl.read_csv(file_path)

polars_load_time = time.perf_counter() - start

print("\nPolars Dataset Shape:")
print(pl_df.shape)


# ============================================================
# 4. LOAD DATASET INTO DUCKDB
# ============================================================

start = time.perf_counter()

con = duckdb.connect(database=":memory:")

con.execute("""
    CREATE TABLE business AS
    SELECT *
    FROM read_csv_auto(?)
""", [file_path])

duckdb_load_time = time.perf_counter() - start

print("\nDuckDB Table Created Successfully!")

print("\nDuckDB Table Structure:")
print(con.execute("DESCRIBE business").df())


# ============================================================
# 5. DUCKDB - FIVE ANALYTICAL SQL QUERIES
# ============================================================

print("\n" + "=" * 70)
print("DUCKDB ANALYTICAL QUERIES")
print("=" * 70)

duck_queries = {

    # QUERY 1: DATASET SUMMARY

    "Dataset Summary": """
        SELECT
            COUNT(*) AS total_records,
            COUNT(DISTINCT order_id) AS total_orders,
            COUNT(DISTINCT product_id) AS unique_products,
            COUNT(DISTINCT seller_id) AS unique_sellers
        FROM business
    """,

    # QUERY 2: REVENUE ANALYSIS

    "Revenue Analysis": """
        SELECT
            ROUND(SUM(price), 2) AS total_revenue,
            ROUND(SUM(freight_value), 2) AS total_freight
        FROM business
    """,

    # QUERY 3: AVERAGE ANALYSIS

    "Average Analysis": """
        SELECT
            ROUND(AVG(price), 2) AS average_price,
            ROUND(AVG(freight_value), 2) AS average_freight
        FROM business
    """,

    # QUERY 4: TOP 10 SELLERS

    "Top 10 Sellers": """
        SELECT
            seller_id,
            COUNT(DISTINCT order_id) AS total_orders,
            ROUND(SUM(price), 2) AS total_sales
        FROM business
        GROUP BY seller_id
        ORDER BY total_sales DESC
        LIMIT 10
    """,

    # QUERY 5: TOP 10 PRODUCTS

    "Top 10 Products": """
        SELECT
            product_id,
            COUNT(*) AS quantity_sold,
            ROUND(SUM(price), 2) AS total_revenue
        FROM business
        GROUP BY product_id
        ORDER BY total_revenue DESC
        LIMIT 10
    """
}


duck_results = {}

start = time.perf_counter()

for name, query in duck_queries.items():

    result = con.execute(query).df()

    duck_results[name] = result

duckdb_query_time = time.perf_counter() - start


print("\nDuckDB Query Results:")

for name, result in duck_results.items():

    print("\n", name)
    print(result.to_string(index=False))


# ============================================================
# 6. PANDAS - SAME FIVE ANALYTICAL OPERATIONS
# ============================================================

print("\n" + "=" * 70)
print("PANDAS ANALYTICAL OPERATIONS")
print("=" * 70)

pandas_results = {}

start = time.perf_counter()

# QUERY 1: DATASET SUMMARY

pandas_results["Dataset Summary"] = pd.DataFrame([{
    "total_records": len(df),
    "total_orders": df["order_id"].nunique(),
    "unique_products": df["product_id"].nunique(),
    "unique_sellers": df["seller_id"].nunique()
}])


# QUERY 2: REVENUE ANALYSIS

pandas_results["Revenue Analysis"] = pd.DataFrame([{
    "total_revenue": round(df["price"].sum(), 2),
    "total_freight": round(df["freight_value"].sum(), 2)
}])


# QUERY 3: AVERAGE ANALYSIS

pandas_results["Average Analysis"] = pd.DataFrame([{
    "average_price": round(df["price"].mean(), 2),
    "average_freight": round(df["freight_value"].mean(), 2)
}])


# QUERY 4: TOP 10 SELLERS

pandas_results["Top 10 Sellers"] = (
    df.groupby("seller_id")
    .agg(
        total_orders=("order_id", "nunique"),
        total_sales=("price", "sum")
    )
    .sort_values("total_sales", ascending=False)
    .head(10)
    .reset_index()
)

pandas_results["Top 10 Sellers"]["total_sales"] = (
    pandas_results["Top 10 Sellers"]["total_sales"].round(2)
)


# QUERY 5: TOP 10 PRODUCTS

pandas_results["Top 10 Products"] = (
    df.groupby("product_id")
    .agg(
        quantity_sold=("product_id", "count"),
        total_revenue=("price", "sum")
    )
    .sort_values("total_revenue", ascending=False)
    .head(10)
    .reset_index()
)

pandas_results["Top 10 Products"]["total_revenue"] = (
    pandas_results["Top 10 Products"]["total_revenue"].round(2)
)


pandas_query_time = time.perf_counter() - start


print("\nPandas Results:")

for name, result in pandas_results.items():

    print("\n", name)
    print(result.to_string(index=False))


# ============================================================
# 7. POLARS - SAME FIVE ANALYTICAL OPERATIONS
# ============================================================

print("\n" + "=" * 70)
print("POLARS ANALYTICAL OPERATIONS")
print("=" * 70)

polars_results = {}

start = time.perf_counter()

# QUERY 1: DATASET SUMMARY

polars_results["Dataset Summary"] = pl.DataFrame({
    "total_records": [pl_df.height],
    "total_orders": [pl_df["order_id"].n_unique()],
    "unique_products": [pl_df["product_id"].n_unique()],
    "unique_sellers": [pl_df["seller_id"].n_unique()]
})


# QUERY 2: REVENUE ANALYSIS

polars_results["Revenue Analysis"] = pl_df.select(
    pl.col("price").sum().round(2).alias("total_revenue"),
    pl.col("freight_value").sum().round(2).alias("total_freight")
)


# QUERY 3: AVERAGE ANALYSIS

polars_results["Average Analysis"] = pl_df.select(
    pl.col("price").mean().round(2).alias("average_price"),
    pl.col("freight_value").mean().round(2).alias("average_freight")
)


# QUERY 4: TOP 10 SELLERS

polars_results["Top 10 Sellers"] = (
    pl_df.group_by("seller_id")
    .agg(
        pl.col("order_id").n_unique().alias("total_orders"),
        pl.col("price").sum().round(2).alias("total_sales")
    )
    .sort("total_sales", descending=True)
    .head(10)
)


# QUERY 5: TOP 10 PRODUCTS

polars_results["Top 10 Products"] = (
    pl_df.group_by("product_id")
    .agg(
        pl.len().alias("quantity_sold"),
        pl.col("price").sum().round(2).alias("total_revenue")
    )
    .sort("total_revenue", descending=True)
    .head(10)
)


polars_query_time = time.perf_counter() - start


print("\nPolars Results:")

for name, result in polars_results.items():

    print("\n", name)
    print(result)


# ============================================================
# 8. VERIFY RESULTS ACROSS ALL THREE TOOLS
# ============================================================

print("\n" + "=" * 70)
print("RESULT VALIDATION")
print("=" * 70)

# Dataset Summary

assert (
    duck_results["Dataset Summary"]["total_records"].iloc[0]
    == pandas_results["Dataset Summary"]["total_records"].iloc[0]
)

assert (
    duck_results["Dataset Summary"]["total_orders"].iloc[0]
    == polars_results["Dataset Summary"]["total_orders"][0]
)

# Revenue

for tool_results in [pandas_results, polars_results]:

    assert np.isclose(
        duck_results["Revenue Analysis"]["total_revenue"].iloc[0],
        (
            tool_results["Revenue Analysis"]["total_revenue"].iloc[0]
            if isinstance(tool_results["Revenue Analysis"], pd.DataFrame)
            else tool_results["Revenue Analysis"]["total_revenue"][0]
        ),
        rtol=1e-5
    )

# Average Price

assert np.isclose(
    duck_results["Average Analysis"]["average_price"].iloc[0],
    pandas_results["Average Analysis"]["average_price"].iloc[0],
    rtol=1e-5
)

print("\nAll validation checks passed successfully!")


# ============================================================
# 9. PERFORMANCE COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("PERFORMANCE COMPARISON")
print("=" * 70)

performance = pd.DataFrame({

    "Tool": [
        "Pandas",
        "DuckDB",
        "Polars"
    ],

    "Loading Time (Seconds)": [
        pandas_load_time,
        duckdb_load_time,
        polars_load_time
    ],

    "Analysis Time (Seconds)": [
        pandas_query_time,
        duckdb_query_time,
        polars_query_time
    ]

})

print("\n", performance.to_string(index=False))


# ============================================================
# 10. PANDAS VS DUCKDB VS POLARS COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("TOOL COMPARISON TABLE")
print("=" * 70)

comparison = pd.DataFrame({

    "Criteria": [
        "Query Language",
        "SQL Support",
        "Large File Analytics",
        "Memory Efficiency",
        "Best Use Case"
    ],

    "Pandas": [
        "Python",
        "No native SQL",
        "Good",
        "Generally memory-based",
        "Data cleaning and EDA"
    ],

    "DuckDB": [
        "SQL",
        "Yes",
        "Excellent",
        "Optimized analytical execution",
        "SQL-based analytics"
    ],

    "Polars": [
        "Python expressions",
        "No native SQL interface",
        "Excellent",
        "Efficient execution",
        "Fast DataFrame processing"
    ]

})

print("\n", comparison.to_string(index=False))


# ============================================================
# 11. SAVE RESULTS AS CSV FILES
# ============================================================

performance.to_csv(
    "w5d3_performance_comparison.csv",
    index=False
)

comparison.to_csv(
    "w5d3_tool_comparison.csv",
    index=False
)

for name, result in duck_results.items():

    safe_name = name.lower().replace(" ", "_")

    result.to_csv(
        f"w5d3_duckdb_{safe_name}.csv",
        index=False
    )


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("WEEK 5 DAY 3 - FINAL SUMMARY")
print("=" * 70)

print("\nDataset Records:", len(df))

print("Total Revenue:", round(df["price"].sum(), 2))

print("Average Price:", round(df["price"].mean(), 2))

print("Unique Orders:", df["order_id"].nunique())

print("Unique Sellers:", df["seller_id"].nunique())

print("\nDuckDB Query Execution Time:",
      round(duckdb_query_time, 5), "seconds")

print("\nPandas Query Execution Time:",
      round(pandas_query_time, 5), "seconds")

print("\nPolars Query Execution Time:",
      round(polars_query_time, 5), "seconds")

print("\nAll output files saved successfully!")

print("\nWEEK 5 DAY 3 COMPLETED SUCCESSFULLY!")

con.close()
