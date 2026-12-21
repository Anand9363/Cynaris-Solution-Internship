
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from groq import Groq
from pptx import Presentation
from pptx.util import Inches, Pt

# ----------------------------------
# 1. Load Dataset
# ----------------------------------

df = pd.read_csv(r"C:\Users\dkart\Downloads\archive\olist_order_items_dataset.csv")

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)

# ----------------------------------
# 2. Perform Basic EDA
# ----------------------------------

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# ----------------------------------
# 3. Generate Five Insights
# ----------------------------------

total_orders = df["order_id"].nunique()
total_products = df["product_id"].nunique()
total_sellers = df["seller_id"].nunique()

total_revenue = df["price"].sum()
average_price = df["price"].mean()

total_freight = df["freight_value"].sum()
average_freight = df["freight_value"].mean()

insights = [
    f"Total unique orders: {total_orders:,}",
    f"Total unique products: {total_products:,}",
    f"Total unique sellers: {total_sellers:,}",
    f"Total item value: Rs.{total_revenue:,.2f}, "
    f"with average item price Rs.{average_price:.2f}",
    f"Total freight value: Rs.{total_freight:,.2f}, "
    f"with average freight Rs.{average_freight:.2f}"
]

print("\nFIVE BUSINESS INSIGHTS")

for i, insight in enumerate(insights, 1):
    print(f"{i}. {insight}")

# ----------------------------------
# 4. Connect to Groq
# ----------------------------------

client = Groq(
    api_key=os.environ.get("Your_API_KEy")
)

# ----------------------------------
# 5. Build Prompt
# ----------------------------------

prompt = f"""
You are an experienced business data analyst.

Analyze the following five business insights.

{chr(10).join(insights)}

Tasks:
1. Generate an executive summary.
2. Keep it approximately 200 words.
3. Explain important business findings.
4. Highlight business opportunities.
5. Give practical recommendations.
6. Do not invent any numbers.
7. Clearly distinguish observations from assumptions.

Use professional business language.
"""

# ----------------------------------
# 6. Generate AI Executive Summary
# ----------------------------------

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "system",
            "content": "You are a professional business analyst."
        },
        {
            "role": "user",
            "content": prompt
        }
    ],
    temperature=0.3,
    max_tokens=500
)

executive_summary = response.choices[0].message.content

print("\nEXECUTIVE SUMMARY")
print(executive_summary)

# ----------------------------------
# 7. Generate PowerPoint
# ----------------------------------

prs = Presentation()

# Title Slide
slide = prs.slides.add_slide(prs.slide_layouts[0])
slide.shapes.title.text = "Indian Business Dataset Analysis"
slide.placeholders[1].text = "Executive Summary – W8D1"

# Five Insight Slides
for i, insight in enumerate(insights, 1):

    slide = prs.slides.add_slide(
        prs.slide_layouts[1]
    )

    slide.shapes.title.text = f"Business Insight {i}"
    slide.placeholders[1].text = insight

# Recommendation Slide
slide = prs.slides.add_slide(prs.slide_layouts[1])

slide.shapes.title.text = "Executive Summary & Recommendations"
slide.placeholders[1].text = executive_summary

# Save PPT
prs.save("W8D1_Executive_Summary.pptx")

print("\nPowerPoint Generated Successfully!")
print("File: W8D1_Executive_Summary.pptx")
