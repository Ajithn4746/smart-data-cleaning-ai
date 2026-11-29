import matplotlib.pyplot as plt
import seaborn as sns


def create_visualizations(df):

    # 1. Anomaly distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="Anomaly")
    plt.title("Normal vs Suspicious Transactions")
    plt.savefig("output/anomaly_distribution.png")
    plt.close()

    # 2. Transaction amount distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(
        data=df,
        x="Transaction Amount",
        hue="Anomaly",
        bins=50
    )
    plt.title("Transaction Amount Distribution")
    plt.savefig("output/transaction_amount.png")
    plt.close()

    # 3. Actual fraud distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="Is Fraudulent")
    plt.title("Actual Fraud Distribution")
    plt.savefig("output/actual_fraud_distribution.png")
    plt.close()

    # 4. Actual fraud vs ML prediction
    plt.figure(figsize=(8, 5))
    sns.countplot(
        data=df,
        x="Is Fraudulent",
        hue="Anomaly"
    )
    plt.title("Actual Fraud vs Anomaly Detection")
    plt.savefig("output/fraud_vs_anomaly.png")
    plt.close()

    print("\nVisualization charts saved successfully!")