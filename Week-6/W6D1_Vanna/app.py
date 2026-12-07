
# app.py

import re
import json

import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from vanna_setup import get_vanna


# Initialize FastAPI
app = FastAPI(
    title="Cynaris AI SQL Analyst",
    description="Natural Language to SQL using Vanna AI",
    version="1.0"
)

# Initialize Vanna
vn = get_vanna()


# Request format
class SQLQuestion(BaseModel):

    question: str = Field(
        min_length=5,
        max_length=500
    )


# Allow only read-only queries
def validate_sql(sql):

    sql = sql.strip()

    # Remove trailing semicolon
    sql = sql.rstrip(";").strip()

    if not re.match(r"^(SELECT|WITH)\b", sql, re.IGNORECASE):
        raise HTTPException(
            status_code=400,
            detail="Only SELECT queries are allowed."
        )

    # Block multiple statements and SQL comments
    if ";" in sql or re.search(r"--|/\*|\*/|#", sql):
        raise HTTPException(
            status_code=400,
            detail="Multiple statements or comments are not allowed."
        )

    forbidden = (
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|"
        r"TRUNCATE|GRANT|REVOKE|REPLACE|CALL|EXEC|"
        r"INTO|OUTFILE|DUMPFILE|LOAD_FILE)\b"
    )

    if re.search(forbidden, sql, re.IGNORECASE):
        raise HTTPException(
            status_code=400,
            detail="Unsafe SQL operation detected."
        )

    return sql


# Health check
@app.get("/")
def home():

    return {
        "message": "Cynaris AI SQL Analyst is running"
    }


# Required API endpoint
@app.post("/cia/sql-analyst")
def sql_analyst(request: SQLQuestion):

    try:

        question = request.question

        # Generate SQL using Vanna
        generated_sql = vn.generate_sql(
            question=question
        )

        if not isinstance(generated_sql, str):
            raise HTTPException(
                status_code=422,
                detail="Vanna could not generate SQL."
            )

        # Validate SQL before execution
        safe_sql = validate_sql(generated_sql)

        # Add a result limit if missing
        if not re.search(r"\bLIMIT\s+\d+", safe_sql, re.IGNORECASE):
            safe_sql += " LIMIT 500"

        # Execute query
        result = vn.run_sql(safe_sql)

        # Convert DataFrame into JSON-safe records
        records = json.loads(
            result.to_json(
                orient="records",
                date_format="iso"
            )
        )

        return {
            "status": "success",
            "question": question,
            "generated_sql": safe_sql,
            "row_count": len(records),
            "results": records
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
