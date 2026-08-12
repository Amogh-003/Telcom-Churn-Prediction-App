# Telecom Customer Churn Prediction System

A machine learning web application that predicts whether a telecom customer is likely to churn (leave the service), built with **scikit-learn** for modeling and **Streamlit** for the interactive front end.

## Overview

Customer churn — when a subscriber stops using a telecom provider's services — is costly to acquire back. This project analyzes customer account and usage data to identify patterns behind churn, trains and compares several classification models, and deploys the best-performing model behind a simple Streamlit interface so a user can enter customer details and get an instant churn prediction.

## Dataset

- **Source:** [Telecom Customer Churn Insights for Analysis](https://www.kaggle.com/datasets/abdullah0a/telecom-customer-churn-insights-for-analysis) (Kaggle, via `kagglehub`)
- **Size:** 1,000 customer records, 10 columns

| Column | Description |
|---|---|
| CustomerID | Unique customer identifier |
| Age | Customer age |
| Gender | Male / Female |
| Tenure | Number of months as a customer |
| MonthlyCharges | Monthly bill amount |
| ContractType | Month-to-Month / One-Year / Two-Year |
| InternetService | DSL / Fiber Optic / (none) |
| TotalCharges | Total amount billed to date |
| TechSupport | Whether the customer has tech support (Yes/No) |
| Churn | Target variable — did the customer churn (Yes/No) |

## Project Workflow

1. **Data loading** — dataset downloaded via `kagglehub` and loaded with `pandas`.
2. **Exploratory Data Analysis (EDA)**
   - Checked structure, summary statistics, and missing values (`InternetService` had missing entries).
   - Visualized churn distribution (pie chart), monthly charges by contract type (bar chart), and distributions of `MonthlyCharges` and `Tenure` (histograms) using `matplotlib`.
3. **Data cleaning & feature engineering**
   - Filled missing `InternetService` values.
   - Dropped `CustomerID` (non-predictive identifier).
   - Encoded `Gender` (Female = 1, Male = 0).
   - One-hot encoded categorical columns (`ContractType`, `InternetService`, `TechSupport`) using `pd.get_dummies`.
   - Encoded target `Churn` (Yes = 1, No = 0).
4. **Train/test split** — 80/20 split via `train_test_split` (`random_state=42`).
5. **Feature scaling** — `StandardScaler` fitted on training data and saved as `scaler.pkl`.
6. **Model training & tuning** — multiple classifiers trained, several tuned with `GridSearchCV` (5-fold CV):

   | Model | Test Accuracy |
   |---|---|
   | Logistic Regression | 0.905 |
   | K-Nearest Neighbors | 0.960 |
   | Support Vector Classifier | 0.970 |
   | Decision Tree | 0.990 |
   | **Random Forest** | **0.990** |

7. **Model selection & export** — the tuned Random Forest classifier was selected as the final model and exported with `joblib` as `model_pkl`, alongside the fitted `scaler.pkl` for use at inference time.

## Tech Stack

- **Language:** Python
- **Data handling:** pandas
- **Visualization:** matplotlib
- **Modeling:** scikit-learn (Logistic Regression, KNN, SVM, Decision Tree, Random Forest, GridSearchCV)
- **Model persistence:** joblib
- **Web app:** Streamlit

## Project Structure

```
├── Main.ipynb              # Data exploration, preprocessing, model training & evaluation
├── app.py                  # Streamlit app for interactive churn prediction
├── model_pkl                # Trained Random Forest model
├── scaler.pkl               # Fitted StandardScaler for input features
├── customer_churn_data.csv  # Raw dataset
└── README.md
```

> Note: adjust the app filename above (`app.py`) if your Streamlit script is named differently.

## Setup & Installation

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   pip install pandas scikit-learn matplotlib joblib streamlit kagglehub
   ```

## Running the App

Make sure `model_pkl` and `scaler.pkl` are in the project directory, then run:

```bash
streamlit run app.py
```

This launches the app in your browser, where you can input a customer's details (age, gender, tenure, monthly charges, contract type, internet service, total charges, tech support) and get a real-time churn prediction.

## Model Input Features

The final model expects the following features (after encoding):
`Age`, `Gender`, `Tenure`, `MonthlyCharges`, `TotalCharges`, and one-hot encoded versions of `ContractType`, `InternetService`, and `TechSupport`.

## Results

The Random Forest model achieved **99% accuracy** on the held-out test set, matching the tuned Decision Tree and outperforming Logistic Regression, KNN, and SVM, making it the model deployed in the app.

## Future Improvements

- Address potential class imbalance more rigorously (e.g., SMOTE) and validate with precision/recall/F1 rather than accuracy alone.
- Add feature importance visualization to the app for explainability.
- Deploy the app (e.g., Streamlit Community Cloud) for public access.

## Author

C A Amogh Jain
