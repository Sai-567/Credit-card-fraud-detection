import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "Dataset"

# 1. LOAD AND JOIN CUSTOMER DETAILS TO EACH TRANSACTION
customers = pd.read_csv(DATA_DIR / "customers.csv")
transactions = pd.read_csv(DATA_DIR / "transactions.csv")
df = transactions.merge(customers[["Customer_ID", "Age", "Card_Type", "Credit_Limit_INR"]],
                        on="Customer_ID", how="left")
print("Rows after joining:", len(df), "| missing after join:", int(df.isna().sum().sum()))

# 2. CHOOSE FEATURES (X) AND TARGET (y)
numeric_cols = ["Amount_INR", "Distance_From_Home_KM", "Transactions_Last_24H",
                "Transaction_Hour", "Age", "Credit_Limit_INR"]
flag_cols = ["Card_Present", "Is_International"]
category_cols = ["Merchant_Category", "Transaction_Channel", "Device_Type", "Card_Type"]

X = df[numeric_cols + flag_cols + category_cols]
y = df["Is_Fraud"]

# 3. SPLIT: 80% TRAIN, 20% TEST (stratify keeps the same fraud share in both)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

print("\nTRAIN rows:", len(X_train), "| fraud:", int(y_train.sum()), f"({y_train.mean()*100:.2f}%)")
print("TEST rows: ", len(X_test), "| fraud:", int(y_test.sum()), f"({y_test.mean()*100:.2f}%)")

# 4. SCALE NUMBERS + ENCODE TEXT (learned from the TRAINING data only)
preprocessor = ColumnTransformer([
    ("scale", StandardScaler(), numeric_cols),
    ("keep", "passthrough", flag_cols),
    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False), category_cols),
])
X_train_ready = preprocessor.fit_transform(X_train)
X_test_ready = preprocessor.transform(X_test)

feature_names = list(preprocessor.get_feature_names_out())
print("\nFEATURES AFTER PREPARATION:", X_train_ready.shape[1])
print(feature_names)

# 5. SAVE EVERYTHING FOR THE MODEL SCRIPT
joblib.dump({
    "X_train": X_train_ready, "X_test": X_test_ready,
    "y_train": y_train.to_numpy(), "y_test": y_test.to_numpy(),
    "feature_names": feature_names, "preprocessor": preprocessor,
    "numeric_cols": numeric_cols, "flag_cols": flag_cols, "category_cols": category_cols,
}, Path(__file__).resolve().parent / "prepared_data.joblib")
print("\nSaved: prepared_data.joblib")