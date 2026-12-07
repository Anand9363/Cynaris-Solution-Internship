
# train_vanna.py

from vanna_setup import get_vanna

vn = get_vanna()

# --------------------------------
# 1. Database schema training
# --------------------------------

vn.train(ddl="""
CREATE TABLE da_bus_routes (
    route_id VARCHAR(20),
    route_name VARCHAR(150),
    supplier_id VARCHAR(20),
    source_city VARCHAR(100),
    destination_city VARCHAR(100),
    distance_km INT,
    standard_transit_days INT,
    carrier_type VARCHAR(50)
);
""")

vn.train(ddl="""
CREATE TABLE da_journey_records (
    record_id INT,
    po_number VARCHAR(50),
    route_id VARCHAR(20),
    supplier_id VARCHAR(20),
    product_category VARCHAR(100),
    order_date DATETIME,
    committed_delivery_date DATETIME,
    actual_delivery_date DATETIME,
    quantity_ordered INT,
    quantity_delivered INT,
    unit_price INT,
    is_on_time INT,
    is_in_full INT,
    otif INT,
    defect_rate FLOAT,
    lead_time_days INT,
    variance_days INT
);
""")

vn.train(ddl="""
CREATE TABLE da_ridership_summary (
    supplier_id VARCHAR(20),
    supplier_name VARCHAR(150),
    supplier_tier VARCHAR(20),
    product_category VARCHAR(100),
    month_year VARCHAR(20),
    total_shipments INT,
    otif_count INT,
    otif_rate FLOAT,
    avg_lead_time_days FLOAT,
    avg_variance_days FLOAT,
    defect_count INT,
    defect_rate FLOAT
);
""")

# --------------------------------
# 2. Five question-SQL pairs
# --------------------------------

training_examples = [

    {
        "question": "What is the total order value?",
        "sql": """
        SELECT SUM(quantity_ordered * unit_price)
        AS total_order_value
        FROM da_journey_records;
        """
    },

    {
        "question": "What is the overall OTIF percentage?",
        "sql": """
        SELECT ROUND(AVG(otif) * 100, 2)
        AS overall_otif_percentage
        FROM da_journey_records;
        """
    },

    {
        "question": "Which product category generates the highest revenue?",
        "sql": """
        SELECT
            product_category,
            SUM(quantity_ordered * unit_price)
            AS total_revenue
        FROM da_journey_records
        GROUP BY product_category
        ORDER BY total_revenue DESC
        LIMIT 1;
        """
    },

    {
        "question": "Show average delivery lead time for each bus route.",
        "sql": """
        SELECT
            r.route_name,
            ROUND(AVG(j.lead_time_days), 2)
            AS average_lead_time
        FROM da_journey_records j
        JOIN da_bus_routes r
            ON j.route_id = r.route_id
        GROUP BY r.route_name
        ORDER BY average_lead_time;
        """
    },

    {
        "question": "Show supplier monthly shipment and OTIF performance.",
        "sql": """
        SELECT
            supplier_name,
            month_year,
            total_shipments,
            otif_rate
        FROM da_ridership_summary
        ORDER BY month_year, supplier_name;
        """
    }

]

# Train all five examples
for example in training_examples:

    vn.train(
        question=example["question"],
        sql=example["sql"]
    )

    print("Training completed:")
    print(example["question"])
    print("-" * 40)

print("\nFIVE TRAINING EXAMPLES COMPLETED!")

# Display saved training data
print(vn.get_training_data())
