import pandas as pd
import numpy as np


def clean_data(df):

    original_rows = len(df)

    # Standardize column names
    df.columns = df.columns.str.strip()

    # Remove duplicate records
    duplicate_count = df.duplicated().sum()
    df = df.drop_duplicates()

    # Clean text columns
    text_columns = df.select_dtypes(include="object").columns

    for col in text_columns:
        df[col] = df[col].astype("string").str.strip()

    # Fill missing values
    for col in df.columns:

        if df[col].isnull().sum() > 0:

            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())

            else:
                df[col] = df[col].fillna("Unknown")

    cleaned_rows = len(df)

    cleaning_summary = {
        "Original Rows": original_rows,
        "Duplicate Rows Removed": int(duplicate_count),
        "Rows After Cleaning": cleaned_rows,
        "Missing Values Remaining": int(df.isnull().sum().sum())
    }

    return df, cleaning_summary