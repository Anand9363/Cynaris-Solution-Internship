# W9D2 – MLflow Model Registry for Analyst Models

## 1. Project Overview

This project demonstrates how to use **MLflow Model Registry** to train, track, register, manage and version machine learning models using an Indian Business Dataset.

The main objective is to understand how machine learning models can be managed centrally, maintain different model versions and load a selected model using an alias.

## 2. Learning Objectives

- Understand MLflow Model Registry.
- Train a Random Forest Regression model.
- Track model parameters and performance metrics.
- Register trained models in MLflow.
- Manage multiple model versions.
- Assign and use model aliases.
- Load registered models for predictions.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| MLflow | Experiment tracking and model registry |
| SQLite | MLflow backend database |
| VS Code | Development environment |

## 4. Dataset Description

A sample Indian Business Dataset was created for this project.

The dataset contains 10 records and 3 columns.

| Column | Description |
|---|---|
| Advertising | Advertising expenditure |
| Customers | Number of customers |
| Sales | Business sales amount |

### Data Quality Checks

- Checked dataset structure.
- Checked column information and data types.
- Checked missing values.
- Confirmed that the sample dataset contains no missing values.

## 5. Implementation Steps

### Step 1: Dataset Creation

Created a sample business dataset using Pandas DataFrame.

### Step 2: Data Preprocessing

Separated the input features and target variable.

- Input features: Advertising, Customers
- Target variable: Sales

### Step 3: Train-Test Split

Split the dataset into training and testing sets.

- Training data: 80%
- Testing data: 20%
- Random state: 42

### Step 4: Model Training

Used Random Forest Regression to predict business sales.

Model parameters:

- Algorithm: RandomForestRegressor
- Number of estimators: 100 for Version 1
- Random state: 42

### Step 5: Model Evaluation

Evaluated model performance using:

- Mean Absolute Error (MAE)
- R-squared (R²) Score

### Step 6: MLflow Experiment Tracking

Configured MLflow experiment tracking using SQLite.

Experiment Name: `Indian_Business_Analysis`

Logged model parameters and performance metrics.

### Step 7: Model Registration

Registered the trained model in MLflow Model Registry.

Registered Model Name:

`Indian_Business_Sales_Model`

### Step 8: Model Versioning

Created and verified three registered model versions.

- Version 1
- Version 2
- Version 3

### Step 9: Champion Alias

Assigned the `champion` alias to Version 2.

Verified the alias using MLflow Client.

### Step 10: Model Loading and Prediction

Loaded the Champion model using its alias:

`models:/Indian_Business_Sales_Model@champion`

Tested the loaded model with new business input data to predict sales.

## 6. Model Performance

Version 1 evaluation results:

| Metric | Result |
|---|---:|
| MAE | 181.5 |
| R² Score | 0.9571 |

These metrics represent the evaluation results from the sample dataset.

## 7. MLflow Model Registry Results

| Item | Result |
|---|---|
| Experiment | Indian_Business_Analysis |
| Registered Model | Indian_Business_Sales_Model |
| Total Versions | 3 |
| Latest Version | Version 3 |
| Champion Alias | champion |
| Champion Version | Version 2 |
| Model Status | READY |

## 8. Project Structure

```text
W9D2-MLflow-Model-Registry/
│
├── w9d2_model_registry.py
├── README.md
├── mlflow.db
└── mlruns/
```

Note: The MLflow database and artifacts are generated locally during execution. Do not commit large or sensitive local artifacts unnecessarily.

## 9. Key Learnings

- Understood MLflow experiment tracking.
- Learned how to register machine learning models.
- Understood model version management.
- Learned how to assign model aliases.
- Loaded registered models using aliases.
- Performed predictions using a registered model.

## 10. Conclusion

Successfully implemented MLflow Model Registry using a sample Indian Business Dataset.

Trained and evaluated a Random Forest Regression model, registered multiple model versions, assigned a Champion alias to Version 2 and tested loading the registered model for business sales prediction.

This project provided practical experience in machine learning model management and version control using MLflow.

---

**Project:** W9D2 – MLflow Model Registry for Analyst Models

**Internship:** Cynaris Solutions – Data Analyst Internship

**Development Environment:** VS Code

**Python Version:** 3.12.10