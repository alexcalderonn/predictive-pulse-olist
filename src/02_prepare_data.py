
import pandas as pd
from pathlib import Path

# Find the project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load the dataset
DATA_PATH = PROJECT_DIR / "data" / "processed" / "olist_modeling_dataset.csv"
df = pd.read_csv(DATA_PATH)

# Convert date columns
df["order_purchase_timestamp"] = pd.to_datetime(
    df["order_purchase_timestamp"]
)

df["order_estimated_delivery_date"] = pd.to_datetime(
    df["order_estimated_delivery_date"]
)

# Create estimated delivery time in days
df["estimated_delivery_days"] = (
    df["order_estimated_delivery_date"]
    - df["order_purchase_timestamp"]
).dt.total_seconds() / 86400

# Sort orders chronologically
df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)

# Separate the target variable
y = df["low_review"]

# Select predictor variables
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

# Display preparation results
print("Predictive Pulse - Modeling Preparation")
print("---------------------------------------")
print(f"Total orders: {len(df):,}")
print(f"Number of predictors: {len(features)}")
print(f"Low-review orders: {y.sum():,}")
print(f"Other-review orders: {(y == 0).sum():,}")

print("\nPredictor columns:")
print(X.columns.tolist())

print("\nMissing values in predictors:")
print(X.isnull().sum().sum())

print("\nTarget distribution:")
print(y.value_counts())

# Split data chronologically: 60% training, 20% validation, 20% testing

total_rows = len(df)

train_end = int(total_rows * 0.60)
validation_end = int(total_rows * 0.80)

X_train = X.iloc[:train_end]
X_validation = X.iloc[train_end:validation_end]
X_test = X.iloc[validation_end:]

y_train = y.iloc[:train_end]
y_validation = y.iloc[train_end:validation_end]
y_test = y.iloc[validation_end:]

# Display split results
print("\nChronological Data Split")
print("------------------------")
print(f"Training orders: {len(X_train):,}")
print(f"Validation orders: {len(X_validation):,}")
print(f"Testing orders: {len(X_test):,}")

print("\nLow-review rate by dataset:")
print(f"Training: {y_train.mean() * 100:.2f}%")
print(f"Validation: {y_validation.mean() * 100:.2f}%")
print(f"Testing: {y_test.mean() * 100:.2f}%")

print("\nDate ranges:")
print(f"Training: {df.iloc[0]['order_purchase_timestamp']} to {df.iloc[train_end - 1]['order_purchase_timestamp']}")
print(f"Validation: {df.iloc[train_end]['order_purchase_timestamp']} to {df.iloc[validation_end - 1]['order_purchase_timestamp']}")
print(f"Testing: {df.iloc[validation_end]['order_purchase_timestamp']} to {df.iloc[-1]['order_purchase_timestamp']}")
