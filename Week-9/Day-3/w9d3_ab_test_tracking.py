
import pandas as pd
import numpy as np
import mlflow
from scipy.stats import ttest_ind

# 1. Create sample business dataset
np.random.seed(42)

df = pd.DataFrame({
    "group": ["A"] * 100 + ["B"] * 100,
    "revenue": np.concatenate([
        np.random.normal(500, 50, 100),
        np.random.normal(550, 50, 100)
    ])
})

print("Dataset:")
print(df.head())

# 2. Separate groups
group_a = df[df["group"] == "A"]["revenue"]
group_b = df[df["group"] == "B"]["revenue"]

# 3. Calculate average revenue
mean_a = group_a.mean()
mean_b = group_b.mean()

print("\nGroup A Average Revenue:", mean_a)
print("Group B Average Revenue:", mean_b)

# 4. Statistical testing
t_stat, p_value = ttest_ind(group_a, group_b)

print("\nT-statistic:", t_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print("Significant difference found")
else:
    print("No significant difference found")

# 5. MLflow experiment tracking
mlflow.set_experiment("Indian_Business_AB_Test")

with mlflow.start_run(run_name="AB_Test_Experiment"):

    mlflow.log_param("control_group", "A")
    mlflow.log_param("treatment_group", "B")
    mlflow.log_param("metric", "Revenue")

    mlflow.log_metric("group_A_revenue", mean_a)
    mlflow.log_metric("group_B_revenue", mean_b)
    mlflow.log_metric("p_value", p_value)
    mlflow.log_metric("t_statistic", t_stat)

    mlflow.log_metric(
        "revenue_difference",
        mean_b - mean_a
    )

    print("\nExperiment tracked successfully!")
