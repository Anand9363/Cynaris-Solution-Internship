
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# 1. Load Dataset
df = pd.read_csv(r"C:\Users\dkart\Downloads\archive\olist_order_items_dataset.csv")

# 2. Basic Dataset Information
print("FIRST 5 ROWS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nDATA TYPES")
print(df.dtypes)

print("\nMISSING VALUES")
print(df.isnull().sum())

# 3. Data Cleaning
df = df.drop_duplicates()

for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include="object").columns:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])

print("\nAFTER DATA CLEANING")
print(df.isnull().sum())

# 4. Statistical Analysis
print("\nDESCRIPTIVE STATISTICS")
print(df.describe(include="all"))

# 5. Numerical Correlation
numeric_df = df.select_dtypes(include=np.number)

if not numeric_df.empty:
    print("\nCORRELATION MATRIX")
    print(numeric_df.corr())

# 6. Distribution Analysis
if not numeric_df.empty:
    numeric_df.hist(figsize=(12, 8), bins=20)
    plt.suptitle("Indian Business Dataset - Distributions")
    plt.tight_layout()
    plt.show()

# 7. Correlation Visualization
if len(numeric_df.columns) >= 2:
    plt.figure(figsize=(10, 6))
    plt.imshow(numeric_df.corr(), cmap="coolwarm", aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(numeric_df.columns)),
               numeric_df.columns, rotation=45, ha="right")
    plt.yticks(range(len(numeric_df.columns)),
               numeric_df.columns)
    plt.title("Business Data Correlation Heatmap")
    plt.tight_layout()
    plt.show()

# 8. Outlier Analysis
for col in numeric_df.columns:
    plt.figure(figsize=(6, 3))
    plt.boxplot(numeric_df[col].dropna())
    plt.title(f"Outlier Analysis - {col}")
    plt.ylabel(col)
    plt.show()

# 9. Key Findings
print("\nKEY FINDINGS")
print("Total Records:", len(df))
print("Total Columns:", len(df.columns))
print("Duplicate Records:", df.duplicated().sum())

if not numeric_df.empty:
    print("\nNumerical Column Averages:")
    print(numeric_df.mean())

# 10. Save Cleaned Dataset
df.to_csv("cleaned_indian_business_dataset.csv", index=False)

print("\nEDA PROJECT COMPLETED SUCCESSFULLY!")
