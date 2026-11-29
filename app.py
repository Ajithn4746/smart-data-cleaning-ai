import pandas as pd
from src.data_cleaner import clean_data
from src.fraud_detector import detect_anomalies
from src.visualizer import create_visualizations
from src.model_evaluator import evaluate_model

# Load the dataset
df = pd.read_csv("data/transactions.csv")

# Display first 5 rows
print("FIRST 5 ROWS:")
print(df.head())

# Dataset shape
print("\nDATASET SHAPE:")
print(df.shape)

# Column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Data types
print("\nDATA TYPES:")
print(df.dtypes)

# Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Duplicate rows
print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())
# ==========================================
# AUTOMATED DATA QUALITY ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("AUTOMATED DATA QUALITY REPORT")
print("=" * 50)

# Missing values report
missing_report = pd.DataFrame({
    "Column": df.columns,
    "Missing_Count": df.isnull().sum().values,
    "Missing_Percentage": (df.isnull().sum().values / len(df)) * 100
})

print("\nMISSING VALUE REPORT:")
print(missing_report)

# Duplicate report
duplicate_count = df.duplicated().sum()

print("\nDUPLICATE REPORT:")
print("Total duplicate rows:", duplicate_count)

# Fraud distribution
print("\nFRAUD DISTRIBUTION:")
print(df["Is Fraudulent"].value_counts())

print("\nFRAUD PERCENTAGE:")
print(df["Is Fraudulent"].value_counts(normalize=True) * 100)

# Numeric summary
print("\nNUMERIC DATA SUMMARY:")
print(df.describe())

# Unique values
print("\nUNIQUE VALUES PER COLUMN:")
print(df.nunique())
# ==========================================
# AUTOMATED DATA CLEANING ENGINE
# ==========================================

print("\n" + "=" * 50)
print("STARTING AUTOMATED DATA CLEANING")
print("=" * 50)

cleaned_df, cleaning_summary = clean_data(df)

print("\nCLEANING SUMMARY:")
for key, value in cleaning_summary.items():
    print(f"{key}: {value}")

# Save cleaned dataset
cleaned_df.to_csv("output/cleaned_transactions.csv", index=False)

print("\nCleaned dataset saved successfully!")
# ==========================================
# ISOLATION FOREST ANOMALY DETECTION
# ==========================================

print("\n" + "=" * 50)
print("STARTING ISOLATION FOREST")
print("=" * 50)

ml_df, model = detect_anomalies(cleaned_df)

# Suspicious transaction report
suspicious_df = ml_df[ml_df["Anomaly"] == "Suspicious"]

print("\nML RESULTS:")
print("Total transactions:", len(ml_df))
print("Suspicious transactions:", len(suspicious_df))
print("Normal transactions:", len(ml_df) - len(suspicious_df))

print("\nSUSPICIOUS TRANSACTION PREVIEW:")
print(suspicious_df.head())

# Save ML results
ml_df.to_csv("output/ml_results.csv", index=False)

suspicious_df.to_csv(
    "output/suspicious_transactions.csv",
    index=False
)

print("\nML files saved successfully!")
# ==========================================
# VISUALIZATION MODULE
# ==========================================

print("\nSTARTING VISUALIZATION")

create_visualizations(ml_df)

print("All charts generated!")
# ==========================================
# MODEL EVALUATION
# ==========================================

print("\nSTARTING MODEL EVALUATION")

evaluate_model(ml_df)

print("\nEvaluation completed!")