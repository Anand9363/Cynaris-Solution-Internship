
# Week 7 - Day 3
# CIA Chart Generation: Plotly + ECharts
# Project: EDA on Indian Business Dataset

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings
import os
import json

warnings.filterwarnings("ignore")

# --------------------------------
# 1. Create Output Folder
# --------------------------------

os.makedirs("outputs", exist_ok=True)

# --------------------------------
# 2. Load Dataset
# --------------------------------

DATA_PATH = r"C:\Users\dkart\Downloads\da_journey_records (1).csv"

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET INFORMATION ==========")

print("Dataset Shape:", df.shape)
print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# --------------------------------
# 3. Data Cleaning
# --------------------------------

df.drop_duplicates(inplace=True)

numeric_columns = df.select_dtypes(include=np.number).columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

categorical_columns = df.select_dtypes(include="object").columns

for col in categorical_columns:
    df[col] = df[col].fillna("Unknown")

print("\n========== CLEANED DATA ==========")
print("Cleaned Dataset Shape:", df.shape)

# --------------------------------
# 4. KPI Summary
# --------------------------------

print("\n========== KPI SUMMARY ==========")

print("Total Records:", len(df))
print("Total Columns:", len(df.columns))
print("Duplicate Records:", df.duplicated().sum())
print("Missing Values:", df.isnull().sum().sum())

# --------------------------------
# 5. Identify Columns
# --------------------------------

numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
categorical_columns = df.select_dtypes(include="object").columns.tolist()

# --------------------------------
# 6. Plotly - Histogram
# --------------------------------

if numeric_columns:
    col = numeric_columns[0]

    fig = px.histogram(
        df,
        x=col,
        title=f"Distribution of {col}",
        template="plotly_white"
    )

    fig.write_html("outputs/histogram.html")
    print("Histogram created successfully!")

# --------------------------------
# 7. Plotly - Bar Chart
# --------------------------------

if categorical_columns:
    category = categorical_columns[0]

    counts = df[category].value_counts().head(10)

    fig = px.bar(
        x=counts.index,
        y=counts.values,
        title=f"Top 10 Categories - {category}",
        labels={"x": category, "y": "Count"},
        template="plotly_white"
    )

    fig.write_html("outputs/bar_chart.html")
    print("Bar chart created successfully!")

# --------------------------------
# 8. Plotly - Scatter Plot
# --------------------------------

if len(numeric_columns) >= 2:

    fig = px.scatter(
        df,
        x=numeric_columns[0],
        y=numeric_columns[1],
        title="Relationship Between Numerical Variables",
        template="plotly_white"
    )

    fig.write_html("outputs/scatter_plot.html")
    print("Scatter plot created successfully!")

# --------------------------------
# 9. Plotly - Correlation Heatmap
# --------------------------------

if len(numeric_columns) >= 2:

    correlation = df[numeric_columns].corr()

    fig = px.imshow(
        correlation,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        title="Business Dataset Correlation Heatmap"
    )

    fig.write_html("outputs/correlation_heatmap.html")
    print("Correlation heatmap created successfully!")

# --------------------------------
# 10. Apache ECharts - HTML Chart
# --------------------------------

if numeric_columns:

    chart_column = numeric_columns[0]

    chart_data = (
        df[chart_column]
        .dropna()
        .head(20)
        .tolist()
    )

    option = {
        "title": {
            "text": f"ECharts - {chart_column} Analysis"
        },
        "tooltip": {},
        "xAxis": {
            "type": "category",
            "data": [f"Record {i+1}" for i in range(len(chart_data))]
        },
        "yAxis": {
            "type": "value"
        },
        "series": [{
            "data": chart_data,
            "type": "bar"
        }]
    }

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Indian Business ECharts Dashboard</title>
        <script src="https://cdn.jsdelivr.net/npm/echarts/dist/echarts.min.js"></script>
    </head>
    <body>
        <h2>Indian Business Dataset - ECharts</h2>
        <div id="chart" style="width:100%;height:500px;"></div>

        <script>
            var chart = echarts.init(document.getElementById('chart'));
            var option = {json.dumps(option)};
            chart.setOption(option);

            window.addEventListener('resize', function() {{
                chart.resize();
            }});
        </script>
    </body>
    </html>
    """

    with open("outputs/echarts_dashboard.html", "w", encoding="utf-8") as file:
        file.write(html_content)

    print("ECharts dashboard created successfully!")

# --------------------------------
# 11. Save Cleaned Dataset
# --------------------------------

df.to_csv("outputs/cleaned_business_data.csv", index=False)

print("\n========== PROJECT COMPLETED ==========")
print("All visualizations saved inside outputs folder.")
