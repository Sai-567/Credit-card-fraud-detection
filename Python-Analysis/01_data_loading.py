import pandas as pd
from pathlib import Path

# Find the Dataset folder next to this script's parent folder
DATA_DIR = Path(__file__).resolve().parent.parent / "Dataset"

# 1. LOAD THE DATA
customers = pd.read_csv(DATA_DIR / "customers.csv")
transactions = pd.read_csv(DATA_DIR / "transactions.csv")

print("DATA LOADED SUCCESSFULLY")

# 2. SIZE OF EACH TABLE
print("\nCUSTOMERS (rows, columns):", customers.shape)
print("TRANSACTIONS (rows, columns):", transactions.shape)

# 3. FIRST 5 ROWS
print("\nFIRST 5 TRANSACTIONS:")
print(transactions.head())

# 4. COLUMN TYPES
print("\nTRANSACTION COLUMN TYPES:")
print(transactions.dtypes)

# 5. MISSING VALUES AND DUPLICATES
print("\nMISSING VALUES IN TRANSACTIONS:", transactions.isna().sum().sum())
print("DUPLICATE TRANSACTION IDs:", transactions["Transaction_ID"].duplicated().sum())

# 6. FRAUD VS LEGITIMATE
fraud_counts = transactions["Is_Fraud"].value_counts()
fraud_percent = transactions["Is_Fraud"].mean() * 100

print("\nFRAUD VS LEGITIMATE COUNTS (0 = legitimate, 1 = fraud):")
print(fraud_counts)
print("\nFRAUD PERCENTAGE:", round(fraud_percent, 2), "%")