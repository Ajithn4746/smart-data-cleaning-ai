import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_anomalies(df):

    # Select useful features
    numeric_features = [
        "Transaction Amount",
        "Quantity",
        "Customer Age",
        "Account Age Days",
        "Transaction Hour"
    ]

    categorical_features = [
        "Payment Method",
        "Product Category",
        "Device Used"
    ]

    # Keep only available features
    numeric_features = [
        col for col in numeric_features if col in df.columns
    ]

    categorical_features = [
        col for col in categorical_features if col in df.columns
    ]

    # Create feature dataset
    features = df[numeric_features + categorical_features].copy()

    # Handle missing numeric values
    for col in numeric_features:
        features[col] = features[col].fillna(features[col].median())

    # Handle missing categorical values
    for col in categorical_features:
        features[col] = features[col].fillna("Unknown").astype(str)

    # Encode categorical variables
    features = pd.get_dummies(features, columns=categorical_features)

    # Train Isolation Forest
    model = IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=42
    )

    predictions = model.fit_predict(features)

    # Convert model output
    df = df.copy()

    df["Anomaly"] = predictions
    df["Anomaly"] = df["Anomaly"].map({
        1: "Normal",
        -1: "Suspicious"
    })

    # Anomaly score
    df["Anomaly Score"] = model.decision_function(features)

    return df, model