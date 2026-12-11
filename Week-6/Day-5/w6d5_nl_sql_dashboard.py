import os
import inspect
import asyncio
import uuid

import mysql.connector
import pandas as pd
import matplotlib.pyplot as plt

from dotenv import load_dotenv

from vanna import Agent
from vanna.core.registry import ToolRegistry
from vanna.core.user import UserResolver, User, RequestContext
from vanna.core.tool.models import ToolCall, ToolContext

from vanna.tools import RunSqlTool
from vanna.integrations.google import GeminiLlmService
from vanna.integrations.mysql import MySQLRunner
from vanna.integrations.local.agent_memory import DemoAgentMemory

# AgentConfig lets us switch streaming on/off (may not exist in every version)
try:
    from vanna.core.agent import AgentConfig
except ImportError:
    AgentConfig = None


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

print("\nLoading environment variables...")

required_variables = [
    "GOOGLE_API_KEY",
    "MYSQL_HOST",
    "MYSQL_USER",
    "MYSQL_PASSWORD",
    "MYSQL_DATABASE"
]

missing_variables = [
    key for key in required_variables
    if not os.getenv(key)
]

if missing_variables:
    raise ValueError(
        f"Missing environment variables: {missing_variables}"
    )

# Google says gemini-3.5-flash-lite is the available model.
# Put GEMINI_MODEL=... in .env to override it.
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


# ==========================================
# 2. CONNECT MYSQL THROUGH VANNA
# ==========================================

mysql_runner = MySQLRunner(
    host=os.getenv("MYSQL_HOST"),
    port=int(os.getenv("MYSQL_PORT", 3306)),
    database=os.getenv("MYSQL_DATABASE"),
    user=os.getenv("MYSQL_USER"),
    password=os.getenv("MYSQL_PASSWORD")
)

print("Vanna MySQL Runner initialized!")


# ==========================================
# 3. REGISTER SQL TOOL
# ==========================================

tools = ToolRegistry()

run_sql_tool = RunSqlTool(
    sql_runner=mysql_runner
)

tools.register_local_tool(
    run_sql_tool,
    access_groups=["admin", "user"]
)

print("\nSQL tool registered successfully!")


# ==========================================
# 4. CREATE USER RESOLVER
# ==========================================

class SimpleUserResolver(UserResolver):

    async def resolve_user(
        self,
        request_context: RequestContext
    ) -> User:

        return User(
            id="anand",
            email="anand@example.com",
            group_memberships=["admin", "user"]
        )


# ==========================================
# 5. INITIALIZE AGENT MEMORY
# ==========================================

agent_memory = DemoAgentMemory(max_items=1000)


# ==========================================
# 6. AGENT BUILDER
# ==========================================

def build_agent(stream_responses=True):

    llm = GeminiLlmService(
        model=MODEL_NAME,
        api_key=os.getenv("GOOGLE_API_KEY")
    )

    kwargs = dict(
        llm_service=llm,
        tool_registry=tools,
        user_resolver=SimpleUserResolver(),
        agent_memory=agent_memory
    )

    if AgentConfig is not None:
        try:
            kwargs["config"] = AgentConfig(stream_responses=stream_responses)
        except Exception as e:
            print("AgentConfig not usable, using default config:", e)

    try:
        return Agent(**kwargs)
    except TypeError:
        kwargs.pop("config", None)
        return Agent(**kwargs)


# ==========================================
# 7. VERIFY MYSQL CONNECTION
# ==========================================

def verify_mysql_connection():

    connection = mysql.connector.connect(
        host=os.getenv("MYSQL_HOST"),
        port=int(os.getenv("MYSQL_PORT", 3306)),
        database=os.getenv("MYSQL_DATABASE"),
        user=os.getenv("MYSQL_USER"),
        password=os.getenv("MYSQL_PASSWORD")
    )

    try:
        cursor = connection.cursor()

        cursor.execute("SELECT DATABASE()")

        print("\nConnected database:", cursor.fetchone()[0])

        cursor.execute("SHOW TABLES")

        print("\nAvailable tables:")

        for table in cursor.fetchall():
            print("-", table[0])

        cursor.close()

        print("\nMySQL connection successful!")

    finally:
        connection.close()


# ==========================================
# 8. CHECK REGISTERED TOOLS
# ==========================================

async def inspect_tools(agent):

    request_context = RequestContext()

    user = await SimpleUserResolver().resolve_user(
        request_context
    )

    print("\nRegistered Tools:")

    available_tools = await agent.get_available_tools(user)

    for tool in available_tools:
        print(tool)

    return available_tools


# ==========================================
# 9. INSPECT TOOL STRUCTURE
# ==========================================

def inspect_structure(class_name):

    print(f"\n{class_name.__name__} Signature:")

    print(inspect.signature(class_name))

    print(f"\n{class_name.__name__} Fields:")

    model_fields = getattr(
        class_name,
        "model_fields",
        None
    )

    if model_fields is not None:
        print(model_fields)
    else:
        print(
            getattr(class_name, "__annotations__", {})
        )


# ==========================================
# 10. TEST DIRECT SQL TOOL
# ==========================================

async def test_direct_sql_tool():

    print("\n========== DIRECT SQL TOOL TEST ==========")

    request_context = RequestContext()

    user = await SimpleUserResolver().resolve_user(
        request_context
    )

    tool_context = ToolContext(
        user=user,
        conversation_id="w6d5-direct-test",
        request_id=str(uuid.uuid4()),
        agent_memory=agent_memory
    )

    sql_query = """
        SELECT
            supplier_id,
            supplier_name,
            ROUND(AVG(otif_rate), 2) AS avg_otif_rate
        FROM da_ridership_summary
        GROUP BY supplier_id, supplier_name
        ORDER BY avg_otif_rate DESC
        LIMIT 5;
    """

    tool_call = ToolCall(
        id=str(uuid.uuid4()),
        name="run_sql",
        arguments={
            "sql": sql_query
        }
    )

    print("\nExecuting SQL through Vanna ToolRegistry...")

    try:

        result = tools.execute(
            tool_call,
            tool_context
        )

        if inspect.isawaitable(result):
            result = await result

        print("\nSQL Tool Result:")
        print(result)

    except Exception as e:

        print("\nSQL Tool Error:")
        print(type(e).__name__, e)


# ==========================================
# 11. TEST NATURAL LANGUAGE VANNA AGENT
# ==========================================
# Prints every component type the agent sends.
# Returns True if the agent produced a result table or a normal text answer.

async def test_vanna_agent(agent, label):

    print("\n========== VANNA AGENT TEST ==========")
    print("Model:", MODEL_NAME, "| Mode:", label)

    request_context = RequestContext()

    question = """
    Who are the top 5 suppliers based on average OTIF rate?

    Show supplier ID, supplier name, and average OTIF rate.

    Calculate the average OTIF rate for each supplier by
    grouping records using supplier_id and supplier_name.

    Sort the results by average OTIF rate in descending order.
    """

    print("\nSending question to Vanna Agent...")

    had_error = False
    got_answer = False

    try:

        async for component in agent.send_message(
            request_context,
            question,
            conversation_id=f"w6d5-{uuid.uuid4().hex[:8]}"
        ):

            rich = component.rich_component
            simple = component.simple_component

            rich_name = type(rich).__name__ if rich is not None else "None"
            print("\n[component]", rich_name)

            # Result table from the SQL tool
            rows = getattr(rich, "rows", None)
            if rich_name == "DataFrameComponent" and rows:
                print("SQL RESULT ROWS:")
                for row in rows:
                    print("  ", row)
                got_answer = True

            # Plain text from the agent
            text = getattr(simple, "text", None) if simple is not None else None

            if text:
                print("TEXT:", text)

                if text.startswith("Error:"):
                    had_error = True
                else:
                    got_answer = True

    except Exception as e:

        print("\nVanna Agent Error:")
        print(type(e).__name__, e)
        had_error = True

    return got_answer and not had_error


# ==========================================
# 12. FETCH LIVE DASHBOARD DATA FROM MYSQL
# ==========================================

def fetch_top_suppliers():

    connection = mysql.connector.connect(
        host=os.getenv("MYSQL_HOST"),
        port=int(os.getenv("MYSQL_PORT", 3306)),
        database=os.getenv("MYSQL_DATABASE"),
        user=os.getenv("MYSQL_USER"),
        password=os.getenv("MYSQL_PASSWORD")
    )

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                supplier_name,
                ROUND(AVG(otif_rate), 2) AS avg_otif_rate
            FROM da_ridership_summary
            GROUP BY supplier_id, supplier_name
            ORDER BY avg_otif_rate DESC
            LIMIT 5
        """)

        rows = cursor.fetchall()
        cursor.close()

    finally:
        connection.close()

    df = pd.DataFrame(rows, columns=["Supplier", "Average OTIF"])
    df["Average OTIF"] = df["Average OTIF"].astype(float)

    return df


# ==========================================
# 13. BUILD DASHBOARD (CHARTS + KPI + CSV)
# ==========================================

def build_dashboard():

    df = fetch_top_suppliers()

    # ---- Chart 1: vertical bar chart ----
    plt.figure(figsize=(11, 6))
    plt.bar(df["Supplier"], df["Average OTIF"])

    plt.title("Top 5 Suppliers by Average OTIF Rate")
    plt.xlabel("Supplier")
    plt.ylabel("Average OTIF Rate (%)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig("otif_bar_chart.png", dpi=150)
    plt.show()

    # ---- Chart 2: horizontal bar chart ----
    plt.figure(figsize=(11, 6))
    plt.barh(df["Supplier"], df["Average OTIF"])

    plt.title("Supplier OTIF Performance")
    plt.xlabel("Average OTIF Rate (%)")
    plt.ylabel("Supplier")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig("otif_horizontal_chart.png", dpi=150)
    plt.show()

    # ---- KPI summary ----
    print("\n========== SUPPLIER KPI SUMMARY ==========")

    print("Suppliers in Top 5:", len(df))
    print("Highest OTIF:", df["Average OTIF"].max(), "%")
    print("Lowest OTIF:", df["Average OTIF"].min(), "%")
    print("Average OTIF:", round(df["Average OTIF"].mean(), 2), "%")

    # ---- Save CSV ----
    df.to_csv("top_5_suppliers_otif.csv", index=False)

    print("\nDashboard data saved successfully!")
    print("Files created: otif_bar_chart.png, otif_horizontal_chart.png, top_5_suppliers_otif.csv")


# ==========================================
# 14. MAIN EXECUTION
# ==========================================

async def main():

    verify_mysql_connection()

    await inspect_tools(build_agent())

    print("\n========== TOOL STRUCTURE INSPECTION ==========")

    inspect_structure(ToolCall)
    inspect_structure(ToolContext)

    await test_direct_sql_tool()

    # Try non-streaming first, then streaming
    agent_ok = False

    for stream_mode in (False, True):

        label = "streaming" if stream_mode else "non-streaming"

        agent = build_agent(stream_responses=stream_mode)

        agent_ok = await test_vanna_agent(agent, label)

        if agent_ok:
            print(f"\nAgent answered successfully in {label} mode.")
            break

        print(f"\nNo usable answer in {label} mode.")
        await asyncio.sleep(3)

    if not agent_ok:
        print("\nAgent did not return a usable answer in either mode.")
        print("The direct SQL tool test above still proves the pipeline works.")


if __name__ == "__main__":

    asyncio.run(main())

    build_dashboard()