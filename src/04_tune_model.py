
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_score, recall_score

# Load dataset
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "olist_modeling_dataset.csv"

df = pd.read_csv(DATA_PATH)

# Prepare dates and estimated delivery feature
df["order_purchase_timestamp"] = pd.to_datetime(
    df["order_purchase_timestamp"]
)

df["order_estimated_delivery_date"] = pd.to_datetime(
    df["order_estimated_delivery_date"]
)

df["estimated_delivery_days"] = (
    df["order_estimated_delivery_date"]
    - df["order_purchase_timestamp"]
).dt.total_seconds() / 86400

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

# Chronological training and validation split
train_end = int(len(df) * 0.60)
validation_end = int(len(df) * 0.80)

X_train = X.iloc[:train_end]
X_validation = X.iloc[train_end:validation_end]

y_train = y.iloc[:train_end]
y_validation = y.iloc[train_end:validation_end]


# Test different class weights
class_weights = [None, "balanced", {0: 1, 1: 2}, {0: 1, 1: 3}]

# Test different probability thresholds
thresholds = [0.30, 0.40, 0.50, 0.60]

results = []

for weight in class_weights:

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(
            class_weight=weight,
            max_iter=1000,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_validation)[:, 1]

    # Calculate top 5% business performance
    capacity = int(np.ceil(len(X_validation) * 0.05))
    top_indices = np.argsort(probabilities)[-capacity:]
    top_actual = y_validation.iloc[top_indices]

    top_5_precision = top_actual.mean()
    top_5_recall = top_actual.sum() / y_validation.sum()

    # Evaluate different probability thresholds
    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        results.append({
            "class_weight": str(weight),
            "threshold": threshold,
            "precision": precision_score(
                y_validation, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_validation, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(
                y_validation, probabilities
            ),
            "top_5_precision": top_5_precision,
            "top_5_recall": top_5_recall
        })

# Display results
results_df = pd.DataFrame(results)

print("Predictive Pulse - Model Tuning Results")
print("----------------------------------------")

print(
    results_df.sort_values(
        ["top_5_precision", "roc_auc"],
        ascending=False
    ).to_string(index=False)
)

