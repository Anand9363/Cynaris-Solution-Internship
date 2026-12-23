
# W8D2 - Business Recommendations
# Project: EDA on Olist Business Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import os

from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from pptx import Presentation

warnings.filterwarnings('ignore')


# =====================================
# 1. LOAD DATASET
# =====================================

df = pd.read_csv(
    r"C:\Users\dkart\Downloads\archive\olist_order_items_dataset.csv"
)

print("\n========== DATASET INFORMATION ==========")

print("Dataset Shape:", df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Preview:")
print(df.head())


# =====================================
# 2. DATA CLEANING
# =====================================

# Convert price and freight_value to numeric

df['price'] = pd.to_numeric(
    df['price'], errors='coerce'
)

df['freight_value'] = pd.to_numeric(
    df['freight_value'], errors='coerce'
)

# Remove rows without price

df = df.dropna(subset=['price'])

# Remove invalid negative prices

df = df[df['price'] >= 0]

print("\nCleaned Dataset Shape:", df.shape)


# =====================================
# 3. BUSINESS ANALYSIS
# =====================================

total_revenue = df['price'].sum()

average_price = df['price'].mean()

total_orders = df['order_id'].nunique()

total_products = df['product_id'].nunique()

total_sellers = df['seller_id'].nunique()

total_freight = df['freight_value'].sum()


# Top seller analysis

seller_revenue = df.groupby(
    'seller_id'
)['price'].sum()

top_seller = seller_revenue.idxmax()

top_seller_revenue = seller_revenue.max()


# Top product analysis

product_revenue = df.groupby(
    'product_id'
)['price'].sum()

top_product = product_revenue.idxmax()

top_product_revenue = product_revenue.max()


# =====================================
# 4. GENERATE FIVE BUSINESS INSIGHTS
# =====================================

insights = [

    f"Total item revenue generated is "
    f"R$ {total_revenue:,.2f}",

    f"Average item selling price is "
    f"R$ {average_price:,.2f}",

    f"The dataset contains {total_orders:,} unique orders",

    f"Seller {top_seller} is the top revenue-generating seller "
    f"with R$ {top_seller_revenue:,.2f}",

    f"Product {top_product} is the top revenue-generating product "
    f"with R$ {top_product_revenue:,.2f}"

]


print("\n========== BUSINESS INSIGHTS ==========")

for i, insight in enumerate(insights, 1):

    print(f"{i}. {insight}")


# =====================================
# 5. GROQ API CONNECTION
# =====================================

# Load .env file from the same folder

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:

    raise ValueError(
        "GROQ_API_KEY not found. Check your .env file."
    )

# Initialize Groq client

client = Groq(api_key=api_key)

print("\nGroq client connected successfully!")


# =====================================
# 6. AI NARRATIVE GENERATION
# =====================================

prompt = f"""
You are a professional business data analyst.

Analyze the following five business insights
from the Olist Brazilian e-commerce dataset.

Business Insights:

{chr(10).join(insights)}

Generate the following:

1. Executive summary in approximately 200 words.
2. Important business observations.
3. Five actionable business recommendations.

Use simple professional English.

Explain how these insights can help business
management make better decisions.

Do not invent data or unsupported facts.

Clearly distinguish between observations
and recommendations.
"""

response = client.chat.completions.create(

    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ],

    temperature=0.3

)

ai_summary = response.choices[0].message.content

print("\n========== AI BUSINESS SUMMARY ==========")

print(ai_summary)


# =====================================
# 7. POWERPOINT GENERATION
# =====================================

prs = Presentation()


# TITLE SLIDE

slide = prs.slides.add_slide(
    prs.slide_layouts[0]
)

slide.shapes.title.text = "Business Analytics Report"

slide.placeholders[1].text = (
    "AI Generated Business Recommendations\n"
    "Olist E-commerce Dataset"
)


# FIVE BUSINESS INSIGHT SLIDES

for i, insight in enumerate(insights, 1):

    slide = prs.slides.add_slide(
        prs.slide_layouts[1]
    )

    slide.shapes.title.text = (
        f"Business Insight {i}"
    )

    slide.placeholders[1].text = insight


# RECOMMENDATION SLIDE

slide = prs.slides.add_slide(
    prs.slide_layouts[1]
)

slide.shapes.title.text = (
    "AI Business Recommendations"
)

slide.placeholders[1].text = ai_summary


# SAVE POWERPOINT

output_file = BASE_DIR / "Business_Recommendations_Report.pptx"

prs.save(output_file)

print("\n========== PROJECT COMPLETED ==========")

print("PowerPoint generated successfully!")

print("Saved at:", output_file)
