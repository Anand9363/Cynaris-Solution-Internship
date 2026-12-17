
import os
import pandas as pd
import mysql.connector
import asyncio
import uuid

from pathlib import Path
from dotenv import load_dotenv

from vanna import Agent
from vanna.core.registry import ToolRegistry
from vanna.core.user import UserResolver, User, RequestContext
from vanna.core.tool import ToolContext

from vanna.integrations.google import GeminiLlmService
from vanna.integrations.mysql import MySQLRunner
from vanna.integrations.local.agent_memory import DemoAgentMemory

from vanna.tools import RunSqlTool
from vanna.tools.agent_memory import (
    SaveQuestionToolArgsTool,
    SearchSavedCorrectToolUsesTool,
    SaveTextMemoryTool
)


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

CSV_PATH = r"C:\Users\dkart\Downloads\archive\olist_order_items_dataset.csv"

MYSQL_HOST = os.getenv("MYSQL_HOST")
MYSQL_USER = os.getenv("MYSQL_USER")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

required = {
    "MYSQL_HOST": MYSQL_HOST,
    "MYSQL_USER": MYSQL_USER,
    "MYSQL_PASSWORD": MYSQL_PASSWORD,
    "MYSQL_DATABASE": MYSQL_DATABASE,
    "GEMINI_API_KEY": GEMINI_API_KEY
}

missing = [key for key, value in required.items() if not value]

if missing:
    raise ValueError(f"Missing .env values: {missing}")

print("\nW7D4: CIA SQL Mode - Vanna Integration")
print("=" * 50)


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(CSV_PATH)

print("\nDataset Loaded Successfully!")
print("Shape:", df.shape)
print("\nDataset Preview:")
print(df.head())

print("\nDataset Columns:")
print(df.columns.tolist())


# ==========================================
# 3. MYSQL CONNECTION
# ==========================================

connection = mysql.connector.connect(
    host=MYSQL_HOST,
    user=MYSQL_USER,
    password=MYSQL_PASSWORD,
    database=MYSQL_DATABASE,
    port=int(os.getenv("MYSQL_PORT", "3306"))
)

cursor = connection.cursor()

print("\nMySQL Connected Successfully!")


# ==========================================
# 4. CREATE MYSQL TABLE
# ==========================================

TABLE_NAME = "indian_business_data"


def get_sql_type(dtype):

    if pd.api.types.is_integer_dtype(dtype):
        return "BIGINT"

    elif pd.api.types.is_float_dtype(dtype):
        return "DOUBLE"

    return "TEXT"


columns = []

for column, dtype in df.dtypes.items():

    safe_column = f"`{column.replace('`', '')}`"

    columns.append(
        f"{safe_column} {get_sql_type(dtype)}"
    )


cursor.execute(
    f"DROP TABLE IF EXISTS {TABLE_NAME}"
)

create_query = f"""
CREATE TABLE {TABLE_NAME} (
    {', '.join(columns)}
)
"""

cursor.execute(create_query)


# ==========================================
# 5. INSERT DATASET
# ==========================================

df = df.astype(object).where(pd.notna(df), None)

column_names = [
    f"`{column.replace('`', '')}`"
    for column in df.columns
]

insert_query = f"""
INSERT INTO {TABLE_NAME}
({', '.join(column_names)})
VALUES ({', '.join(['%s'] * len(df.columns))})
"""

records = df.values.tolist()

batch_size = 1000

for start in range(0, len(records), batch_size):

    batch = records[start:start + batch_size]

    cursor.executemany(
        insert_query,
        batch
    )

    connection.commit()

    print(
        f"Inserted {min(start + batch_size, len(records))}"
        f"/{len(records)} records"
    )

print("\nDataset inserted into MySQL!")


# ==========================================
# 6. VERIFY DATABASE
# ==========================================

cursor.execute(
    f"SELECT COUNT(*) FROM {TABLE_NAME}"
)

total_records = cursor.fetchone()[0]

print("\nMYSQL DATA VERIFICATION")
print("Total Records:", total_records)


# ==========================================
# 7. GEMINI CONFIGURATION
# ==========================================

llm = GeminiLlmService(
    model="gemini-2.5-flash",
    api_key=GEMINI_API_KEY
)

print("\nGemini AI initialized successfully!")


# ==========================================
# 8. VANNA MYSQL RUNNER
# ==========================================

sql_runner = MySQLRunner(
    host=MYSQL_HOST,
    database=MYSQL_DATABASE,
    user=MYSQL_USER,
    password=MYSQL_PASSWORD
)

print("Vanna MySQL Runner initialized successfully!")


# ==========================================
# 9. AGENT MEMORY
# ==========================================

agent_memory = DemoAgentMemory(
    max_items=1000
)

print("Vanna Agent Memory initialized successfully!")


# ==========================================
# 10. USER RESOLVER
# ==========================================

class SimpleUserResolver(UserResolver):

    async def resolve_user(
        self,
        request_context: RequestContext
    ) -> User:

        return User(
            id="cia-user",
            email="cia@example.com",
            group_memberships=["admin"]
        )


user_resolver = SimpleUserResolver()

print("User Resolver initialized successfully!")


# ==========================================
# 11. REGISTER TOOLS
# ==========================================

tools = ToolRegistry()

tools.register_local_tool(
    RunSqlTool(sql_runner=sql_runner),
    access_groups=["admin"]
)

tools.register_local_tool(
    SaveQuestionToolArgsTool(),
    access_groups=["admin"]
)

tools.register_local_tool(
    SearchSavedCorrectToolUsesTool(),
    access_groups=["admin"]
)

tools.register_local_tool(
    SaveTextMemoryTool(),
    access_groups=["admin"]
)

print("Vanna Tools registered successfully!")


# ==========================================
# 12. CREATE VANNA AGENT
# ==========================================

agent = Agent(
    llm_service=llm,
    tool_registry=tools,
    user_resolver=user_resolver,
    agent_memory=agent_memory
)

print("Vanna AI Agent initialized successfully!")


# ==========================================
# 13. DATABASE SCHEMA
# ==========================================

schema_information = """
Database: indian_business

Table: indian_business_data

Dataset: Olist Brazilian E-commerce Order Items

Total records: 112650

Columns:

1. order_id - Order identifier
2. order_item_id - Item sequence number
3. product_id - Product identifier
4. seller_id - Seller identifier
5. shipping_limit_date - Shipping deadline
6. price - Product price
7. freight_value - Shipping cost

SQL Analysis:

Total order items:
COUNT(*)

Total product revenue:
SUM(price)

Total freight:
SUM(freight_value)

Average product price:
AVG(price)

Unique products:
COUNT(DISTINCT product_id)

Unique sellers:
COUNT(DISTINCT seller_id)

Use table indian_business_data for all queries.
"""


# ==========================================
# 14. FIVE TRAINING EXAMPLES
# ==========================================

training_examples = [

    {
        "question": "How many order items are there?",
        "sql": """
            SELECT COUNT(*) AS total_order_items
            FROM indian_business_data
        """
    },

    {
        "question": "What is the total product revenue?",
        "sql": """
            SELECT SUM(price) AS total_revenue
            FROM indian_business_data
        """
    },

    {
        "question": "What is the total freight value?",
        "sql": """
            SELECT SUM(freight_value) AS total_freight
            FROM indian_business_data
        """
    },

    {
        "question": "What is the average product price?",
        "sql": """
            SELECT AVG(price) AS average_price
            FROM indian_business_data
        """
    },

    {
        "question": "Show the top 10 products by order item count",
        "sql": """
            SELECT
                product_id,
                COUNT(*) AS total_items
            FROM indian_business_data
            GROUP BY product_id
            ORDER BY total_items DESC
            LIMIT 10
        """
    }

]


# ==========================================
# 15. TRAIN VANNA
# ==========================================

async def train_vanna():

    training_user = User(
        id="cia-user",
        email="cia@example.com",
        group_memberships=["admin"]
    )

    # FIX: Provide all required ToolContext fields
    context = ToolContext(
        user=training_user,
        conversation_id="w7d4-training",
        request_id=str(uuid.uuid4()),
        agent_memory=agent_memory
    )

    print("\n" + "=" * 50)
    print("VANNA TRAINING STARTED")
    print("=" * 50)

    # Save database schema
    await agent_memory.save_text_memory(
        content=schema_information,
        context=context
    )

    print("\nDatabase schema saved successfully!")

    successful_examples = 0

    for index, example in enumerate(training_examples, 1):

        print(
            f"\nTraining Example {index}: "
            f"{example['question']}"
        )

        try:

            # Verify SQL manually using MySQL
            cursor.execute(example["sql"])

            result = cursor.fetchall()

            print("SQL Verification: SUCCESS")
            print("Sample Result:", result[:3])

            # Save question and SQL pattern
            await agent_memory.save_tool_usage(
                question=example["question"],
                tool_name="run_sql",
                args={"sql": example["sql"]},
                context=context,
                success=True
            )

            successful_examples += 1

            print("Vanna Memory: Saved successfully!")

        except Exception as error:

            print("Training Failed:", error)

    print("\n" + "=" * 50)
    print("TRAINING SUMMARY")
    print("=" * 50)

    print(
        "Successful Training Examples:",
        successful_examples
    )

    print(
        "Failed Training Examples:",
        len(training_examples) - successful_examples
    )

    return successful_examples


# ==========================================
# 16. TEN TEST QUESTIONS
# ==========================================

questions = [

    "How many order items are there?",

    "What is the total product revenue?",

    "What is the total freight value?",

    "What is the average product price?",

    "Show the top 10 products by order item count",

    "Show the top 5 sellers by total revenue",

    "What is the highest product price?",

    "What is the lowest product price?",

    "How many unique products are available?",

    "Show total revenue for each seller"

]


# ==========================================
# 17. MAIN EXECUTION
# ==========================================

async def main():

    successful_examples = await train_vanna()

    print("\n" + "=" * 50)
    print("10 NATURAL LANGUAGE TEST QUESTIONS")
    print("=" * 50)

    for index, question in enumerate(questions, 1):

        print(f"{index}. {question}")

    print("\n" + "=" * 50)
    print("W7D4 FINAL SUMMARY")
    print("=" * 50)

    print("Dataset Records:", total_records)
    print("Database:", MYSQL_DATABASE)
    print("Table:", TABLE_NAME)
    print("Training Examples:", successful_examples)
    print("Test Questions Prepared:", len(questions))
    print("LLM Model: Gemini 2.5 Flash")

    print("\nVanna SQL Setup Completed!")


try:

    asyncio.run(main())

finally:

    cursor.close()
    connection.close()

    print("\nMySQL Connection Closed!")
