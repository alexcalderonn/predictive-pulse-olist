
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix
)

# Find the project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load the dataset
DATA_PATH = PROJECT_DIR / "data" / "processed" / "olist_modeling_dataset.csv"
df = pd.read_csv(DATA_PATH)

# Prepare dates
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

X_train = X.iloc[:validation_end]
X_test = X.iloc[validation_end:]

y_train = y.iloc[:validation_end]
y_test = y.iloc[validation_end:]

# Build the selected Logistic Regression model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic_regression", LogisticRegression(
        class_weight={0: 1, 1: 2},
        max_iter=1000,
        random_state=42
    ))
])

# Train using training data only
model.fit(X_train, y_train)

# Predict test probabilities
test_probabilities = model.predict_proba(X_test)[:, 1]

# Apply the selected 0.30 threshold
test_predictions = (
    test_probabilities >= 0.30
).astype(int)

# Calculate test performance
print("Predictive Pulse - Final Test Evaluation")
print("----------------------------------------")

print(f"Test orders: {len(X_test):,}")
print(f"Accuracy: {accuracy_score(y_test, test_predictions):.4f}")
print(f"Precision: {precision_score(y_test, test_predictions, zero_division=0):.4f}")
print(f"Recall: {recall_score(y_test, test_predictions, zero_division=0):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, test_probabilities):.4f}")

# Evaluate the highest-risk 5% of test orders
capacity = int(np.ceil(len(X_test) * 0.05))
top_indices = np.argsort(test_probabilities)[-capacity:]

top_actual = y_test.iloc[top_indices]

print("\nTop 5% Highest-Risk Test Orders")
print("--------------------------------")
print(f"Orders selected: {capacity:,}")
print(f"Low-review orders identified: {top_actual.sum():,}")
print(f"Precision at 5%: {top_actual.mean():.4f}")
print(f"Recall at 5%: {top_actual.sum() / y_test.sum():.4f}")

# Display confusion matrix
print("\nConfusion Matrix")
print("----------------")
print(confusion_matrix(y_test, test_predictions))

# Create a comparison chart
actual_low_review_rate = y_test.mean()
model_top_5_precision = top_actual.mean()

labels = ["Actual Low-Review Rate", "Model Top-5% Precision"]
values = [
    actual_low_review_rate * 100,
    model_top_5_precision * 100
]

plt.figure(figsize=(8, 5))
plt.bar(labels, values)

plt.title("Predictive Pulse: Model Outreach Performance")
plt.ylabel("Percentage (%)")
plt.ylim(0, 35)

for index, value in enumerate(values):
    plt.text(index, value + 0.5, f"{value:.2f}%", ha="center")

plt.tight_layout()

# Save the chart
FIGURE_DIR = PROJECT_DIR / "outputs" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

plt.savefig(
    FIGURE_DIR / "top_5_precision_comparison.png",
    dpi=300
)

print("\nChart saved to outputs/figures/top_5_precision_comparison.png")

plt.show()

# Create confusion matrix chart
cm = confusion_matrix(y_test, test_predictions)

plt.figure(figsize=(7, 5))
plt.imshow(cm)

plt.title("Predictive Pulse: Confusion Matrix")
plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")

plt.xticks([0, 1], ["Other Review", "Low Review"])
plt.yticks([0, 1], ["Other Review", "Low Review"])

for row in range(2):
    for column in range(2):
        plt.text(
            column,
            row,
            f"{cm[row, column]:,}",
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "confusion_matrix.png",
    dpi=300
)

print("Confusion matrix chart saved to outputs/figures/confusion_matrix.png")

plt.show()

# Save the highest-risk test orders for the AI component
high_risk_orders = df.iloc[validation_end:].copy()

high_risk_orders["predicted_risk"] = test_probabilities

high_risk_orders = high_risk_orders.sort_values(
    "predicted_risk",
    ascending=False
)

# Select the highest-risk 5%
high_risk_orders = high_risk_orders.head(capacity)

# Save the results
OUTPUT_DIR = PROJECT_DIR / "outputs" / "tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

high_risk_orders.to_csv(
    OUTPUT_DIR / "high_risk_orders.csv",
    index=False
)

print("\nHigh-risk orders saved to outputs/tables/high_risk_orders.csv")
