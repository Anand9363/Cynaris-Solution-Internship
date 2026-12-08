
import os
import duckdb
from dotenv import load_dotenv
from vanna.remote import VannaDefault

# ======================================
# W6D2 - VANNA AI TRAINING
# ======================================

load_dotenv()

API_KEY = os.getenv("VANNA_API_KEY")
MODEL = os.getenv("VANNA_MODEL")

if not API_KEY or not MODEL:
    raise ValueError("Please configure Vanna credentials in .env")

DB_PATH = os.path.abspath("indian_business.db")

# Connect Vanna
vn = VannaDefault(
    model=MODEL,
    api_key=API_KEY
)

vn.connect_to_duckdb(url=DB_PATH)

print("Vanna connected to DuckDB successfully!")

# ======================================
# STEP 1: TRAIN DATABASE SCHEMA
# ======================================

schema = """
CREATE TABLE bus_routes (
    route_id VARCHAR,
    route_name VARCHAR,
    supplier_id VARCHAR,
    source_city VARCHAR,
    destination_city VARCHAR,
    distance_km BIGINT,
    standard_transit_days BIGINT,
    carrier_type VARCHAR
);

CREATE TABLE journey_records (
    record_id BIGINT,
    po_number VARCHAR,
    route_id VARCHAR,
    supplier_id VARCHAR,
    product_category VARCHAR,
    order_date VARCHAR,
    committed_delivery_date VARCHAR,
    actual_delivery_date VARCHAR,
    quantity_ordered BIGINT,
    quantity_delivered BIGINT,
    unit_price BIGINT,
    is_on_time BIGINT,
    is_in_full BIGINT,
    otif BIGINT,
    defect_rate DOUBLE,
    lead_time_days BIGINT,
    variance_days BIGINT
);

CREATE TABLE ridership_summary (
    supplier_id VARCHAR,
    supplier_name VARCHAR,
    supplier_tier VARCHAR,
    product_category VARCHAR,
    month_year VARCHAR,
    total_shipments BIGINT,
    otif_count BIGINT,
    otif_rate DOUBLE,
    avg_lead_time_days DOUBLE,
    avg_variance_days DOUBLE,
    defect_count BIGINT,
    defect_rate DOUBLE
);
"""

# Add schema information
for statement in schema.split(";"):
    if statement.strip():
        vn.train(ddl=statement.strip() + ";")

print("\nDatabase schema training completed!")

# ======================================
# STEP 2: TRAIN 5 QUESTION-SQL PAIRS
# ======================================

training_examples = [

    {
        "question": "How many total journeys are recorded?",
        "sql": """
        SELECT COUNT(*) AS total_journeys
        FROM journey_records;
        """
    },

    {
        "question": "Which suppliers delivered the highest total quantity?",
        "sql": """
        SELECT
            supplier_id,
            SUM(quantity_delivered) AS total_quantity
        FROM journey_records
        GROUP BY supplier_id
        ORDER BY total_quantity DESC;
        """
    },

    {
        "question": "What is the average delivery lead time for each supplier?",
        "sql": """
        SELECT
            supplier_id,
            ROUND(AVG(lead_time_days), 2) AS avg_lead_time
        FROM journey_records
        GROUP BY supplier_id
        ORDER BY avg_lead_time;
        """
    },

    {
        "question": "Show monthly OTIF performance for each supplier.",
        "sql": """
        SELECT
            supplier_id,
            supplier_name,
            month_year,
            otif_rate
        FROM ridership_summary
        ORDER BY supplier_id, month_year;
        """
    },

    {
        "question": "Which product categories have the highest purchase value?",
        "sql": """
        SELECT
            product_category,
            SUM(quantity_delivered * unit_price) AS total_value
        FROM journey_records
        GROUP BY product_category
        ORDER BY total_value DESC;
        """
    }
]

for example in training_examples:

    vn.train(
        question=example["question"],
        sql=example["sql"]
    )

    print("\nTraining completed:")
    print("Question:", example["question"])

print("\n===================================")
print("VANNA TRAINING COMPLETED!")
print("Total Q&A examples:", len(training_examples))
print("===================================")

# Display saved training data
training_data = vn.get_training_data()

print("\nSaved Vanna Training Data:")
print(training_data)

