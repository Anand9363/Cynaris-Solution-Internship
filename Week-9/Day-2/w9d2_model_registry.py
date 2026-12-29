
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# --------------------------------
# STEP 1: Create Indian Business Dataset
# --------------------------------

data = {
    "Advertising": [100, 200, 150, 300, 250,
                    400, 350, 500, 450, 600],

    "Customers": [20, 30, 25, 45, 40,
                  55, 50, 70, 65, 80],

    "Sales": [1000, 1500, 1300, 2200, 2000,
              2800, 2600, 3500, 3300, 4000]
}

df = pd.DataFrame(data)

print("\nIndian Business Dataset:")
print(df)

# --------------------------------
# STEP 2: Data Quality Checking
# --------------------------------

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# --------------------------------
# STEP 3: Separate Features and Target
# --------------------------------

X = df[["Advertising", "Customers"]]
y = df["Sales"]

# --------------------------------
# STEP 4: Split Training and Testing Data
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# --------------------------------
# STEP 5: Configure MLflow
# --------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("Indian_Business_Analysis")

# --------------------------------
# STEP 6: Train and Track Model
# --------------------------------

with mlflow.start_run(run_name="Sales_Prediction_Model"):

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\nModel Performance:")
    print("MAE:", mae)
    print("R2 Score:", r2)

    # Log parameters
    mlflow.log_param("model_name", "RandomForestRegressor")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("random_state", 42)

    # Log metrics
    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("R2_Score", r2)

    # --------------------------------
    # STEP 7: Register Model
    # --------------------------------

    model_info = mlflow.sklearn.log_model(
    sk_model=model,
    name="sales_prediction",
    registered_model_name="Indian_Business_Sales_Model",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)

    print("\nModel registered successfully!")

    print("Model URI:", model_info.model_uri)

# --------------------------------
# STEP 8: Load Registered Model
# --------------------------------

registered_model = mlflow.sklearn.load_model(
    model_info.model_uri
)

print("\nRegistered Model Loaded Successfully!")

# --------------------------------
# STEP 9: Make New Prediction
# --------------------------------

new_business = pd.DataFrame({
    "Advertising": [700],
    "Customers": [90]
})

predicted_sales = registered_model.predict(new_business)

print("\nNew Business Prediction:")
print("Predicted Sales:", predicted_sales[0])

print("\nW9D2 MLflow Model Registry Completed!")



# --------------------------------
# STEP 10: Train Model Version 2
# --------------------------------

with mlflow.start_run(run_name="Sales_Prediction_Model_V2"):

    model_v2 = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model_v2.fit(X_train, y_train)

    predictions_v2 = model_v2.predict(X_test)

    mae_v2 = mean_absolute_error(y_test, predictions_v2)
    r2_v2 = r2_score(y_test, predictions_v2)

    print("\nModel Version 2 Performance:")
    print("MAE:", mae_v2)
    print("R2 Score:", r2_v2)

    mlflow.log_param("model_name", "RandomForestRegressor")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("random_state", 42)

    mlflow.log_metric("MAE", mae_v2)
    mlflow.log_metric("R2_Score", r2_v2)

    model_info_v2 = mlflow.sklearn.log_model(
        sk_model=model_v2,
        name="sales_prediction",
        registered_model_name="Indian_Business_Sales_Model",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )

    print("\nModel Version 2 registered successfully!")
    print("Model URI:", model_info_v2.model_uri)
