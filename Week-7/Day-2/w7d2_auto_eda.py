
# Week 7 Day 2 - CIA Auto EDA
# ydata-profiling + SweetViz Integration

import pandas as pd
import warnings

warnings.filterwarnings("ignore")

# --------------------------------
# 1. Import Libraries
# --------------------------------

from ydata_profiling import ProfileReport
import sweetviz as sv

# --------------------------------
# 2. Load Dataset
# --------------------------------

df = pd.read_csv(r"C:\Users\dkart\Downloads\da_journey_records (1).csv")

print("Dataset Loaded Successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

# --------------------------------
# 3. Basic Data Analysis
# --------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe(include="all"))

# --------------------------------
# 4. Generate YData Profiling
# --------------------------------

profile = ProfileReport(
    df,
    title="Indian Business Dataset - EDA Report",
    explorative=True
)

profile.to_file("ydata_eda_report.html")

print("\nYData Profiling Report Generated!")

# --------------------------------
# 5. Generate SweetViz Report
# --------------------------------

sweet_report = sv.analyze(df)

sweet_report.show_html(
    "sweetviz_eda_report.html",
    open_browser=False
)

print("\nSweetViz Report Generated!")

# --------------------------------
# 6. Identify Business Insights
# --------------------------------

print("\n========== BUSINESS INSIGHTS ==========")

print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

# --------------------------------
# 7. Tool Comparison
# --------------------------------

print("\n========== TOOL COMPARISON ==========")

print("""
YData Profiling:
Provides detailed statistical analysis,
missing values, correlations and distributions.

SweetViz:
Provides visual analysis, feature comparisons
and easy-to-understand graphical reports.

Recommendation:
YData Profiling is useful for detailed technical
analysis, while SweetViz is useful for presenting
visual insights to business stakeholders.
""")

print("\nW7D2 AUTO EDA COMPLETED SUCCESSFULLY!")
