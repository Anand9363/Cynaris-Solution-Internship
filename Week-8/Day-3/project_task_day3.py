
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# 1. Load dataset
df = pd.read_csv(r"C:\Users\dkart\Downloads\archive\olist_order_items_dataset.csv"
)

print("Dataset Shape:", df.shape)
print(df.head())

# 2. Perform EDA
insights = []

insights.append(f"Dataset contains {df.shape[0]} rows and {df.shape[1]} columns.")

numeric_df = df.select_dtypes(include=np.number)

if not numeric_df.empty:
    for col in numeric_df.columns[:4]:
        insights.append(
            f"Average {col} is {numeric_df[col].mean():.2f}."
        )

while len(insights) < 5:
    insights.append(
        f"Column {df.columns[len(insights)]} is available for further analysis."
    )

print("\nEDA Insights:")
for insight in insights:
    print("-", insight)

# 3. Generate executive summary using Groq
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

prompt = f"""
You are a professional business data analyst.

Based on these five EDA insights:
{insights}

Generate a professional executive summary in approximately 200 words.
Include important findings and business recommendations.
"""

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {"role": "user", "content": prompt}
    ],
    temperature=0.3
)

summary = response.choices[0].message.content

print("\nExecutive Summary:")
print(summary)

# 4. Create PowerPoint presentation
prs = Presentation()

# Title slide
slide = prs.slides.add_slide(prs.slide_layouts[0])
slide.shapes.title.text = "Indian Business Dataset Analysis"
slide.placeholders[1].text = "EDA and AI-Powered Business Insights"

# Five insight slides
for i, insight in enumerate(insights, start=1):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = f"Business Insight {i}"
    slide.placeholders[1].text = insight

# Recommendation slide
slide = prs.slides.add_slide(prs.slide_layouts[1])
slide.shapes.title.text = "Executive Summary & Recommendations"
slide.placeholders[1].text = summary

# 5. Save PowerPoint
output_file = "Indian_Business_Analysis_Report.pptx"
prs.save(output_file)

print("\nPowerPoint generated successfully:", output_file)
