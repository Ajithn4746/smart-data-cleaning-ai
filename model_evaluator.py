from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate_model(df):

    # Convert actual fraud labels into binary values
    y_true = df["Is Fraudulent"].astype(int)

    # Convert ML predictions into binary values
    y_pred = (df["Anomaly"] == "Suspicious").astype(int)

    # Accuracy
    accuracy = accuracy_score(y_true, y_pred)

    print("\nMODEL EVALUATION")
    print("=" * 50)

    print("Accuracy:", accuracy)

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        zero_division=0
    ))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    # Plot confusion matrix
    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Fraud"],
        yticklabels=["Normal", "Fraud"]
    )

    plt.title("Fraud Detection Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig("output/confusion_matrix.png")
    plt.close()

    print("\nConfusion matrix saved successfully!")