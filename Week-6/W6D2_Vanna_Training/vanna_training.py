
import duckdb
import pandas as pd
import os
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# W6D2 - VANNA TRAINING
# Project: EDA on Indian Business Dataset
# ==========================================

print("=" * 60)
print("W6D2 - VANNA TRAINING: DATABASE SETUP")
print("=" * 60)

# Step 1: Create database connection
con = duckdb.connect("indian_business.db")

print("\nDatabase connected successfully!")

# Step 2: Dataset folder path
DATA_PATH = r"D:\Cynaris Solution Internship\Cynaris Solution\Week-6\W6D2_Vanna_Training\data"

# Step 3: Dataset files and table names
files = {
    "bus_routes": "da_bus_routes.csv",
    "journey_records": "da_journey_records.csv",
    "ridership_summary": "da_ridership_summary.csv"
}

# Step 4: Load datasets into DuckDB
for table_name, filename in files.items():

    file_path = os.path.join(DATA_PATH, filename)

    print("\n" + "-" * 60)
    print(f"Loading dataset: {filename}")

    # Check whether file exists
    if not os.path.exists(file_path):
        print(f"ERROR: File not found: {file_path}")
        continue

    try:
        # Read CSV
        df = pd.read_csv(file_path)

        # Register DataFrame
        con.register("temp_df", df)

        # Create database table
        con.execute(
            f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM temp_df"
        )

        con.unregister("temp_df")

        print(f"Table created successfully: {table_name}")
        print("Dataset shape:", df.shape)
        print("Total rows:", len(df))
        print("Total columns:", len(df.columns))

        print("\nColumn Names:")
        print(df.columns.tolist())

        print("\nFirst 5 Records:")
        print(df.head())

    except Exception as e:
        print(f"Error loading {filename}: {e}")

# Step 5: Display database schema
print("\n" + "=" * 60)
print("DATABASE SCHEMA")
print("=" * 60)

for table_name in files:

    try:
        schema = con.execute(
            f"DESCRIBE {table_name}"
        ).df()

        print(f"\nTable Name: {table_name}")
        print(schema)

    except Exception as e:
        print(f"Could not describe {table_name}: {e}")

# Step 6: Verify tables
print("\n" + "=" * 60)
print("DATABASE TABLE VERIFICATION")
print("=" * 60)

tables = con.execute("SHOW TABLES").df()

print(tables)

# Step 7: Final message
print("\n" + "=" * 60)
print("W6D2 DATABASE SETUP COMPLETED!")
print("=" * 60)

con.close()

print("\nDatabase connection closed.")
