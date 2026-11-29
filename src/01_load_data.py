
import pandas as pd
from pathlib import Path

# Find the project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Locate the modeling dataset
DATA_PATH = PROJECT_DIR / "data" / "processed" / "olist_modeling_dataset.csv"

# Load the dataset
df = pd.read_csv(DATA_PATH)

# Display basic information
print("Predictive Pulse - Dataset Check")
print("--------------------------------")
print(f"Total orders: {len(df):,}")
print(f"Total columns: {len(df.columns)}")

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

# Check the target variable distribution
print("\nLow Review Distribution:")
print(df["low_review"].value_counts())

print("\nLow Review Percentages:")
print(df["low_review"].value_counts(normalize=True) * 100)

# Convert date columns into datetime format
df["order_purchase_timestamp"] = pd.to_datetime(
    df["order_purchase_timestamp"]
)

df["order_estimated_delivery_date"] = pd.to_datetime(
    df["order_estimated_delivery_date"]
)

# Calculate estimated delivery time in days
df["estimated_delivery_days"] = (
    df["order_estimated_delivery_date"]
    - df["order_purchase_timestamp"]
).dt.total_seconds() / 86400

print("\nEstimated Delivery Days:")
print(df["estimated_delivery_days"].describe())
