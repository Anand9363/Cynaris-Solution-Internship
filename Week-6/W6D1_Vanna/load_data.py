
# load_data.py

import os
import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine, URL

load_dotenv()

# MySQL connection
connection_url = URL.create(
    drivername="mysql+pymysql",
    username=os.getenv("MYSQL_IMPORT_USER"),
    password=os.getenv("MYSQL_IMPORT_PASSWORD"),
    host=os.getenv("MYSQL_HOST"),
    port=int(os.getenv("MYSQL_PORT", 3306)),
    database=os.getenv("MYSQL_DATABASE")
)

engine = create_engine(connection_url)

# Dataset paths
DATASETS = {
    "da_bus_routes": "data/da_bus_routes.csv",
    "da_journey_records": "data/da_journey_records.csv",
    "da_ridership_summary": "data/da_ridership_summary.csv"
}

# Load datasets into MySQL
for table_name, file_path in DATASETS.items():

    print("\n" + "=" * 50)
    print("Loading:", table_name)

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    # Convert journey date fields when present
    if table_name == "da_journey_records":
        date_columns = [
            "order_date",
            "committed_delivery_date",
            "actual_delivery_date"
        ]

        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(
                    df[col], errors="coerce"
                )

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    # Upload to MySQL
    df.to_sql(
        name=table_name,
        con=engine,
        if_exists="replace",
        index=False,
        chunksize=500
    )

    print(f"{table_name} uploaded successfully!")

# Verify tables
with engine.connect() as connection:

    for table_name in DATASETS:

        result = pd.read_sql(
            f"SELECT COUNT(*) AS total_rows FROM `{table_name}`",
            connection
        )

        print(
            table_name,
            "Rows:",
            result.iloc[0]["total_rows"]
        )

engine.dispose()

print("\nALL DATASETS LOADED SUCCESSFULLY!")
