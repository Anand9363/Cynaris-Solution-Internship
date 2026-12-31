
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# --------------------------------
# 1. Create sample business dataset
# --------------------------------

df = pd.DataFrame({
    "revenue": [50000, 70000, 30000, 90000, 45000, 80000,
                25000, 65000, 85000, 40000, 75000, 55000,
                35000, 95000, 60000, 20000, 72000, 88000,
                48000, 68000],
    "employees": [10, 15, 5, 20, 8, 18, 4, 14, 22, 7,
                  17, 12, 6, 25, 13, 3, 16, 21, 9, 15],
    "marketing_spend": [5000, 7000, 2000, 9000, 4000, 8000,
                        1500, 6500, 8500, 3500, 7500, 5500,
                        2500, 9500, 6000, 1000, 7200, 8800,
                        4500, 6800],
    "business_success": [1, 1, 0, 1, 0, 1, 0, 1, 1, 0,
                         1, 1, 0, 1, 1, 0, 1, 1, 0, 1]
})

print("Dataset Preview:")
print(df.head())

# --------------------------------
# 2. Prepare data
# --------------------------------

X = df[["revenue", "employees", "marketing_spend"]]
y = df["business_success"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# --------------------------------
# 3. Create MLflow experiment
# --------------------------------

mlflow.set_experiment("Indian_Business_Model_Comparison")

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=3, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=4, random_state=42
    ),
    "Logistic Regression": LogisticRegression(max_iter=1000)
}

# --------------------------------
# 4. Train and track model versions
# --------------------------------

for model_name, model in models.items():

    with mlflow.start_run(run_name=model_name):

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        # Log model parameters
        mlflow.log_param("model_name", model_name)

        # Log evaluation metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        # Save trained model
        mlflow.sklearn.log_model(
            model,
            name="business_model"
        )

        print(f"\nModel: {model_name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")

print("\nAll model experiments completed successfully!")
