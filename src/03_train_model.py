
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score
)

# Find the project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load the dataset
DATA_PATH = PROJECT_DIR / "data" / "processed" / "olist_modeling_dataset.csv"
df = pd.read_csv(DATA_PATH)

# Convert dates
df["order_purchase_timestamp"] = pd.to_datetime(
    df["order_purchase_timestamp"]
)

df["order_estimated_delivery_date"] = pd.to_datetime(
    df["order_estimated_delivery_date"]
)

# Create estimated delivery time
df["estimated_delivery_days"] = (
    df["order_estimated_delivery_date"]
    - df["order_purchase_timestamp"]
).dt.total_seconds() / 86400

# Sort orders chronologically
df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)

# Select predictors
features = [
    "estimated_delivery_days",
    "item_count",
    "unique_product_count",
    "seller_count",
    "total_price",
    "total_freight",
    "avg_product_weight_g",
    "avg_product_length_cm",
    "avg_product_height_cm",
    "avg_product_width_cm",
    "payment_count",
    "total_payment_value",
    "max_installments",
    "used_credit_card",
    "used_boleto",
    "used_voucher",
    "used_debit_card"
]

X = df[features]
y = df["low_review"]

# Chronological split: 60% training, 20% validation, 20% testing
total_rows = len(df)
train_end = int(total_rows * 0.60)
validation_end = int(total_rows * 0.80)

X_train = X.iloc[:train_end]
X_validation = X.iloc[train_end:validation_end]
y_train = y.iloc[:train_end]
y_validation = y.iloc[train_end:validation_end]

# Build Logistic Regression pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic_regression", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

# Train the model
model.fit(X_train, y_train)

# Predict validation probabilities
validation_probabilities = model.predict_proba(X_validation)[:, 1]

# Predictions using the default 0.50 threshold
validation_predictions = (
    validation_probabilities >= 0.50
).astype(int)

# Evaluate validation performance
print("Predictive Pulse - Logistic Regression")
print("--------------------------------------")

print(f"Accuracy: {accuracy_score(y_validation, validation_predictions):.4f}")
print(f"Precision: {precision_score(y_validation, validation_predictions, zero_division=0):.4f}")
print(f"Recall: {recall_score(y_validation, validation_predictions, zero_division=0):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_validation, validation_probabilities):.4f}")

# Evaluate the highest-risk 5% of orders
capacity = int(np.ceil(len(X_validation) * 0.05))

top_indices = np.argsort(validation_probabilities)[-capacity:]

top_5_actual = y_validation.iloc[top_indices]

top_5_precision = top_5_actual.mean()
top_5_recall = top_5_actual.sum() / y_validation.sum()

print("\nTop 5% Highest-Risk Orders")
print("--------------------------")
print(f"Orders selected: {capacity:,}")
print(f"Low-review orders identified: {top_5_actual.sum():,}")
print(f"Precision at 5%: {top_5_precision:.4f}")
print(f"Recall at 5%: {top_5_recall:.4f}")

print("\nRandom-selection baseline:")
print(f"Expected precision: {y_validation.mean():.4f}")
print("Expected recall: approximately 0.0500")
