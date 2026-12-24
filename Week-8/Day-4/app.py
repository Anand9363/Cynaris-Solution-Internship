
from fastapi import FastAPI, HTTPException
import pandas as pd
import os

app = FastAPI(
    title="Indian Business Dataset API",
    description="API for Indian Business Dataset EDA",
    version="1.0.0"
)

DATA_PATH = os.getenv(
    "DATA_PATH",
   r"C:\Users\dkart\Downloads\archive\olist_order_items_dataset.csv"

)

def load_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )
    return pd.read_csv(DATA_PATH)


@app.get("/")
def home():
    return {
        "message": "Indian Business Dataset API is running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/summary")
def summary():
    try:
        df = load_data()

        return {
            "total_rows": int(df.shape[0]),
            "total_columns": int(df.shape[1]),
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum())
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/columns")
def columns():
    try:
        df = load_data()
        return {"columns": df.columns.tolist()}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/preview")
def preview(limit: int = 5):
    try:
        if limit < 1 or limit > 100:
            raise HTTPException(
                status_code=400,
                detail="Limit must be between 1 and 100"
            )

        df = load_data()

        return {
            "records": df.head(limit).fillna("").to_dict(
                orient="records"
            )
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
