
import os
import re
import mysql.connector

from flask import Flask, request, jsonify
from dotenv import load_dotenv
from vanna.core.user import User
from vanna.core.user import SimpleUserResolver
from vanna.core.agent import AgentMemory
from vanna import Agent
from vanna.core.registry import ToolRegistry
from vanna.integrations.google import GeminiLlmService
from vanna.integrations.mysql import MySQLRunner
from vanna.tools import RunSqlTool
from vanna.core.user import UserResolver, User, RequestContext
from vanna.integrations.local.agent_memory import DemoAgentMemory

load_dotenv()

app = Flask(__name__)

# --------------------------------
# 1. MySQL Configuration
# --------------------------------

MYSQL_CONFIG = {
    "host": os.getenv("MYSQL_HOST"),
    "user": os.getenv("MYSQL_USER"),
    "password": os.getenv("MYSQL_PASSWORD"),
    "database": os.getenv("MYSQL_DATABASE")
}

# --------------------------------
# 2. Initialize Vanna AI
# --------------------------------

llm = GeminiLlmService(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY")
)

sql_runner = MySQLRunner(
    host=os.getenv("MYSQL_HOST"),
    database=os.getenv("MYSQL_DATABASE"),
    user=os.getenv("MYSQL_USER"),
    password=os.getenv("MYSQL_PASSWORD")
)

print("Vanna MySQL Runner initialized successfully!")

tools = ToolRegistry()

tools.register_local_tool(
    RunSqlTool(sql_runner=sql_runner),
    access_groups=["admin"]
)


agent = Agent(
    llm_service=llm,
    tool_registry=tools
)

print("Vanna AI initialized successfully!")

# --------------------------------
# 3. Validate SQL
# --------------------------------

def validate_sql(sql):

    if not isinstance(sql, str) or not sql.strip():
        return False

    query = sql.strip().rstrip(";")

    # Only allow SELECT queries
    if not re.match(r"^SELECT\b", query, re.IGNORECASE):
        return False

    # Block multiple statements
    if ";" in query:
        return False

    blocked = [
        "INSERT", "UPDATE", "DELETE",
        "DROP", "ALTER", "TRUNCATE",
        "CREATE", "GRANT", "REVOKE"
    ]

    for word in blocked:
        if re.search(rf"\b{word}\b", query, re.IGNORECASE):
            return False

    return True

# --------------------------------
# 4. Health Check API
# --------------------------------

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "status": "success",
        "message": "CIA SQL Analyst API is running!"
    })

# --------------------------------
# 5. SQL Analyst API
# --------------------------------

@app.route("/cia/sql-analyst", methods=["POST"])
def sql_analyst():

    try:
        data = request.get_json(silent=True) or {}

        question = data.get("question", "").strip()

        if not question:
            return jsonify({
                "status": "error",
                "message": "Please provide a question"
            }), 400

        # Generate SQL using Vanna agent
        from vanna.core.user import User

        user = User(
            id="cia-user",
            email="cia@example.com",
            group_memberships=["admin"]
        )

        result = agent.send_message(
            user=user,
            message=question
        )

        return jsonify({
            "status": "success",
            "question": question,
            "agent_response": str(result)
        })

    except Exception as e:

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

# --------------------------------
# 6. Run Flask Application
# --------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
