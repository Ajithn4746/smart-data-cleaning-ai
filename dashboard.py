
import streamlit as st
import pandas as pd
from pathlib import Path

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Smart Data Cleaning & Fraud Analytics",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0f172a;
    color: white;
}
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1e293b, #334155);
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #475569;
}
[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
}
[data-testid="stMetricValue"] {
    color: white !important;
}
h1, h2, h3 {
    color: #f8fafc !important;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.title("📊 Smart Data Cleaning & Fraud Analytics")
st.caption("Automated Data Quality • Preprocessing • Anomaly Detection • Analytics")

# ==========================================
# LOAD DATA WITH CACHE
# ==========================================

DATA_PATH = Path("output/ml_results.csv")

if not DATA_PATH.exists():
    st.error("ML results file not found. Run app.py first.")
    st.stop()

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

df = load_data(str(DATA_PATH))

# ==========================================
# SIDEBAR FILTERS
# ==========================================

st.sidebar.markdown("## 🛡️ FraudGuard AI")
st.sidebar.caption("Smart Data Intelligence")
st.sidebar.divider()

filtered_df = df

# Fraud filter

fraud_filter = st.sidebar.selectbox(
    "Fraud Status",
    ["All", "Fraud", "Non-Fraud"]
)

if fraud_filter == "Fraud":
    filtered_df = filtered_df[
        filtered_df["Is Fraudulent"] == 1
    ]

elif fraud_filter == "Non-Fraud":
    filtered_df = filtered_df[
        filtered_df["Is Fraudulent"] == 0
    ]

# Device filter

device_filter = "All"

if "Device Used" in df.columns:

    device_options = sorted(
        df["Device Used"].dropna().unique().tolist()
    )

    device_filter = st.sidebar.selectbox(
        "Device",
        ["All"] + device_options
    )

    if device_filter != "All":
        filtered_df = filtered_df[
            filtered_df["Device Used"] == device_filter
        ]

# Category filter

category_filter = "All"

if "Product Category" in df.columns:

    category_options = sorted(
        df["Product Category"].dropna().unique().tolist()
    )

    category_filter = st.sidebar.selectbox(
        "Product Category",
        ["All"] + category_options
    )

    if category_filter != "All":
        filtered_df = filtered_df[
            filtered_df["Product Category"] == category_filter
        ]

# Payment filter

payment_filter = "All"

if "Payment Method" in df.columns:

    payment_options = sorted(
        df["Payment Method"].dropna().unique().tolist()
    )

    payment_filter = st.sidebar.selectbox(
        "Payment Method",
        ["All"] + payment_options
    )

    if payment_filter != "All":
        filtered_df = filtered_df[
            filtered_df["Payment Method"] == payment_filter
        ]

# Amount filter

if "Transaction Amount" in df.columns:

    amount_min = float(df["Transaction Amount"].min())
    amount_max = float(df["Transaction Amount"].max())

    if amount_min < amount_max:

        amount_range = st.sidebar.slider(
            "Transaction Amount",
            min_value=amount_min,
            max_value=amount_max,
            value=(amount_min, amount_max)
        )

        filtered_df = filtered_df[
            (filtered_df["Transaction Amount"] >= amount_range[0]) &
            (filtered_df["Transaction Amount"] <= amount_range[1])
        ]

# ==========================================
# NAVIGATION
# ==========================================

st.sidebar.divider()

page = st.sidebar.radio(
    "Dashboard Navigation",
    [
        "Overview",
        "Data Quality",
        "Fraud Analytics",
        "Suspicious Transactions",
        "Data Explorer"
    ]
)

st.sidebar.caption("Smart Data Cleaning & Fraud Detection System")
st.sidebar.caption("Python • Pandas • Scikit-learn • Streamlit")

# ==========================================
# CHART SAMPLE
# ==========================================

# Keep full filtered data for calculations and downloads.
# Use a sample for chart rendering.

if len(filtered_df) > 100000:

    chart_df = filtered_df.sample(
        n=100000,
        random_state=42
    )

else:
    chart_df = filtered_df

# ==========================================
# KPI CALCULATIONS
# ==========================================

total_transactions = len(filtered_df)

total_fraud = int(
    filtered_df["Is Fraudulent"].sum()
) if "Is Fraudulent" in filtered_df.columns else 0

total_suspicious = int(
    (filtered_df["Anomaly"] == "Suspicious").sum()
) if "Anomaly" in filtered_df.columns else 0

fraud_percentage = (
    (total_fraud / total_transactions) * 100
    if total_transactions > 0 else 0
)

# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.header("📈 Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Transactions", f"{total_transactions:,}")
    c2.metric("Actual Fraud", f"{total_fraud:,}")
    c3.metric("Suspicious", f"{total_suspicious:,}")
    c4.metric("Fraud Percentage", f"{fraud_percentage:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Anomaly Distribution")

        if "Anomaly" in filtered_df.columns:
            st.bar_chart(
                filtered_df["Anomaly"].value_counts()
            )

    with right:

        st.subheader("Actual Fraud Distribution")

        if "Is Fraudulent" in filtered_df.columns:

            fraud_counts = filtered_df["Is Fraudulent"].value_counts()

            fraud_counts.index = fraud_counts.index.map(
                {0: "Non-Fraud", 1: "Fraud"}
            )

            st.bar_chart(fraud_counts)

    st.divider()

    st.subheader("Transaction Amount Distribution")

    if "Transaction Amount" in chart_df.columns:

        st.histogram_placeholder = None

        amount_chart = chart_df[
            "Transaction Amount"
        ].dropna()

        st.bar_chart(
            amount_chart.value_counts().sort_index()
        )

    st.divider()

    st.subheader("Transaction Preview")

    st.dataframe(
        filtered_df.head(100),
        use_container_width=True
    )

# ==========================================
# DATA QUALITY
# ==========================================

elif page == "Data Quality":

    st.header("🧹 Data Quality Analysis")

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", f"{len(filtered_df):,}")
    c2.metric("Columns", f"{filtered_df.shape[1]}")
    c3.metric("Duplicate Rows", f"{filtered_df.duplicated().sum():,}")

    st.divider()

    st.subheader("Missing Values")

    missing_data = filtered_df.isnull().sum()
    missing_data = missing_data[missing_data > 0]

    if len(missing_data) > 0:
        st.bar_chart(missing_data)
        st.dataframe(missing_data.rename("Missing Values"))
    else:
        st.success("No missing values detected.")

    st.divider()

    st.subheader("Data Types")

    dtype_df = pd.DataFrame({
        "Column": filtered_df.columns,
        "Data Type": filtered_df.dtypes.astype(str).values
    })

    st.dataframe(dtype_df, use_container_width=True)

    st.divider()

    st.subheader("Statistical Summary")

    st.dataframe(
        filtered_df.describe(),
        use_container_width=True
    )

# ==========================================
# FRAUD ANALYTICS
# ==========================================

elif page == "Fraud Analytics":

    st.header("🚨 Fraud Analytics")

    c1, c2, c3 = st.columns(3)

    c1.metric("Transactions", f"{total_transactions:,}")
    c2.metric("Actual Fraud", f"{total_fraud:,}")
    c3.metric("Suspicious Records", f"{total_suspicious:,}")

    st.divider()

    if "Payment Method" in filtered_df.columns:

        st.subheader("Transactions by Payment Method")

        st.bar_chart(
            filtered_df["Payment Method"].value_counts()
        )

    st.divider()

    if "Product Category" in filtered_df.columns:

        st.subheader("Transactions by Product Category")

        st.bar_chart(
            filtered_df["Product Category"].value_counts()
        )

    st.divider()

    if "Device Used" in filtered_df.columns:

        st.subheader("Transactions by Device")

        st.bar_chart(
            filtered_df["Device Used"].value_counts()
        )

    st.divider()

    if (
        "Is Fraudulent" in filtered_df.columns
        and "Payment Method" in filtered_df.columns
    ):

        st.subheader("Fraud by Payment Method")

        fraud_payment = filtered_df.groupby(
            "Payment Method"
        )["Is Fraudulent"].sum()

        st.bar_chart(fraud_payment)

    if (
        "Is Fraudulent" in filtered_df.columns
        and "Product Category" in filtered_df.columns
    ):

        st.subheader("Fraud by Product Category")

        fraud_category = filtered_df.groupby(
            "Product Category"
        )["Is Fraudulent"].sum()

        st.bar_chart(fraud_category)

# ==========================================
# SUSPICIOUS TRANSACTIONS
# ==========================================

elif page == "Suspicious Transactions":

    st.header("⚠️ Suspicious Transactions")

    if "Anomaly" in filtered_df.columns:

        suspicious_df = filtered_df[
            filtered_df["Anomaly"] == "Suspicious"
        ]

        st.metric(
            "Suspicious Transactions",
            f"{len(suspicious_df):,}"
        )

        st.divider()

        # Limit table rendering for browser performance.

        st.dataframe(
            suspicious_df.head(5000),
            use_container_width=True
        )

        st.caption("Table preview limited to 5,000 rows.")

        st.download_button(
            "⬇️ Download Suspicious Transactions",
            data=suspicious_df.to_csv(index=False),
            file_name="suspicious_transactions.csv",
            mime="text/csv"
        )

# ==========================================
# DATA EXPLORER
# ==========================================

elif page == "Data Explorer":

    st.header("🔍 Data Explorer")

    st.metric(
        "Filtered Records",
        f"{len(filtered_df):,}"
    )

    st.divider()

    st.dataframe(
        filtered_df.head(5000),
        use_container_width=True,
        height=500
    )

    st.caption("Table preview limited to 5,000 rows.")

    st.download_button(
        "⬇️ Download Filtered Dataset",
        data=filtered_df.to_csv(index=False),
        file_name="filtered_transactions.csv",
        mime="text/csv"
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Smart Data Cleaning & Fraud Analytics | "
    "Python • Pandas • Machine Learning • Streamlit"
)
