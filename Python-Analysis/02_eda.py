import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "Dataset"
CHART_DIR = BASE / "Documentation" / "EDA-Charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

transactions = pd.read_csv(DATA_DIR / "transactions.csv")
transactions["Transaction_DateTime"] = pd.to_datetime(transactions["Transaction_DateTime"])

# Chart style: dark background with neon colours
plt.style.use("dark_background")
CYAN, RED, ORANGE, VIOLET = "#00E5FF", "#FF4D6D", "#FFB703", "#7C4DFF"

# ---------- 1. SUMMARY NUMBERS ----------
print("AVERAGE AMOUNT (0 = legitimate, 1 = fraud):")
print(transactions.groupby("Is_Fraud")["Amount_INR"].mean().round(2))

print("\nAVERAGE DISTANCE FROM HOME KM:")
print(transactions.groupby("Is_Fraud")["Distance_From_Home_KM"].mean().round(1))

print("\nFRAUD RATE BY CHANNEL (%):")
print((transactions.groupby("Transaction_Channel")["Is_Fraud"].mean() * 100).round(2).sort_values(ascending=False))

print("\nFRAUD RATE: INTERNATIONAL VS DOMESTIC (%):")
print((transactions.groupby("Is_International")["Is_Fraud"].mean() * 100).round(2))

# ---------- 2. CHART: FRAUD VS LEGITIMATE ----------
counts = transactions["Is_Fraud"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(["Legitimate", "Fraud"], counts.values, color=[CYAN, RED])
ax.bar_label(bars, fmt="{:,.0f}")
ax.set_title("Fraud vs Legitimate Transactions")
ax.set_ylabel("Number of transactions")
plt.tight_layout()
plt.savefig(CHART_DIR / "01_fraud_vs_legitimate.png", dpi=150)
plt.close()

# ---------- 3. CHART: AMOUNT DISTRIBUTION ----------
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(transactions[transactions["Is_Fraud"] == 0]["Amount_INR"], bins=60, range=(0, 40000),
        alpha=0.7, color=CYAN, label="Legitimate", density=True)
ax.hist(transactions[transactions["Is_Fraud"] == 1]["Amount_INR"], bins=60, range=(0, 40000),
        alpha=0.7, color=RED, label="Fraud", density=True)
ax.set_title("Transaction Amount: Fraud vs Legitimate")
ax.set_xlabel("Amount (INR)")
ax.set_ylabel("Share of transactions")
ax.legend()
plt.tight_layout()
plt.savefig(CHART_DIR / "02_amount_distribution.png", dpi=150)
plt.close()

# ---------- 4. CHART: FRAUD RATE BY HOUR ----------
by_hour = transactions.groupby("Transaction_Hour")["Is_Fraud"].mean() * 100
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(by_hour.index, by_hour.values, color=ORANGE, marker="o", linewidth=2.5)
ax.set_title("Fraud Rate by Hour of the Day")
ax.set_xlabel("Hour (0 = midnight)")
ax.set_ylabel("Fraud rate (%)")
ax.set_xticks(range(0, 24, 2))
ax.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(CHART_DIR / "03_fraud_by_hour.png", dpi=150)
plt.close()

# ---------- 5. CHART: FRAUD RATE BY MERCHANT CATEGORY ----------
by_cat = (transactions.groupby("Merchant_Category")["Is_Fraud"].mean() * 100).sort_values()
fig, ax = plt.subplots(figsize=(9, 5.5))
bars = ax.barh(by_cat.index, by_cat.values, color=VIOLET)
ax.bar_label(bars, fmt="%.2f%%", padding=3)
ax.set_title("Fraud Rate by Merchant Category")
ax.set_xlabel("Fraud rate (%)")
plt.tight_layout()
plt.savefig(CHART_DIR / "04_fraud_by_category.png", dpi=150)
plt.close()

print("\nCharts saved in:", CHART_DIR)