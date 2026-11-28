"""Exploratory data analysis.

Owner: Person 2 (Tech Lead + Baseline and Analysis Engineer) - Youssef Nabil

Agreed function (see PROJECT_SETUP_GUIDE.md, Section 5):
    run_eda(df) -> None
        Prints and plots the EDA: target imbalance, missing and "unknown"
        values, duplicates, numeric histograms, categorical bar charts,
        IQR outliers, correlation heatmap.

`df` is the output of src.data.load_data() (all columns, target "y" still
"yes"/"no", duplicates already removed).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

TARGET = "y"


def _show(obj):
    """Use Jupyter's display() when available, otherwise print."""
    try:
        from IPython.display import display
        display(obj)
    except Exception:
        print(obj)


def _feature_types(df):
    numerical = df.select_dtypes(include=np.number).columns.tolist()
    # everything non-numeric is categorical (works for 'object' and 'string' dtypes)
    categorical = [c for c in df.select_dtypes(exclude=np.number).columns
                   if c != TARGET]
    return numerical, categorical


def run_eda(df):
    """Run the full EDA on the combined DataFrame. Returns None."""
    numerical, categorical = _feature_types(df)

    # ---- 1. Overview -----------------------------------------------------
    print("DATASET OVERVIEW")
    print("=" * 45)
    print("Shape:", df.shape)
    print("\nNumerical features  :", numerical)
    print("Categorical features:", categorical)
    print("\nStatistical summary (numerical):")
    _show(df[numerical].describe())
    print("\nSummary (categorical):")
    _show(df[categorical + [TARGET]].describe())

    # ---- 2. Target distribution (imbalance) ------------------------------
    print("\nTARGET DISTRIBUTION")
    print("=" * 45)
    counts = df[TARGET].value_counts()
    percentages = df[TARGET].value_counts(normalize=True) * 100
    print(counts.to_string())
    print("\nPercentages:")
    print(percentages.round(2).to_string())

    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x=TARGET, order=counts.index)
    plt.title("Bank Marketing Target Distribution")
    plt.xlabel("Term Deposit Subscription")
    plt.ylabel("Number of Customers")
    plt.show()

    # ---- 3. Data quality: missing, unknown, duplicates -------------------
    print("\nDATA QUALITY")
    print("=" * 45)
    missing = df.isnull().sum()
    print("Missing values per column (NaN):")
    _show(missing[missing > 0] if missing.sum() > 0 else missing)
    print("Total missing values:", int(missing.sum()))

    unknown = (df[categorical] == "unknown").sum()
    print("\n'unknown' values per column:")
    _show(unknown[unknown > 0])
    print("Total 'unknown' values:", int(unknown.sum()))

    print("\nDuplicate rows:", int(df.duplicated().sum()))

    # ---- 4. Distributions ------------------------------------------------
    df[numerical].hist(figsize=(16, 12), bins=30)
    plt.suptitle("Numerical Features Distribution")
    plt.tight_layout()
    plt.show()

    for column in categorical:
        plt.figure(figsize=(9, 4))
        df[column].value_counts().head(15).plot(kind="bar")
        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Count")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    # ---- 5. Outliers (IQR) -----------------------------------------------
    rows = []
    for column in numerical:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[column] < lower) | (df[column] > upper)).sum())
        rows.append({
            "Feature": column,
            "Outliers": n_out,
            "Outlier %": round(100 * n_out / len(df), 2),
            "Lower Bound": lower,
            "Upper Bound": upper,
        })
    print("\nOUTLIERS (IQR method)")
    print("=" * 45)
    _show(pd.DataFrame(rows))

    # ---- 6. Correlation heatmap ------------------------------------------
    plt.figure(figsize=(12, 8))
    sns.heatmap(df[numerical].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Numerical Features Correlation")
    plt.tight_layout()
    plt.show()

    # ---- 7. Findings -----------------------------------------------------
    majority_share = percentages.iloc[0]
    print("\nEDA FINDINGS")
    print("=" * 45)
    print("1. The dataset has numerical and categorical features.")
    print("2. The target is binary (yes / no).")
    print(f"3. The target is imbalanced: the majority class is "
          f"{majority_share:.1f}% of the rows.")
    print(f"4. 'unknown' appears {int(unknown.sum())} times in categorical "
          f"features; NaN appears {int(missing.sum())} times.")
    print(f"5. Duplicate rows remaining: {int(df.duplicated().sum())}.")
    print("6. Numerical outliers were measured with the IQR method.")
    print("7. Numerical correlations were inspected in the heatmap.")
    print("\nModelling decisions:")
    print("- Impute real missing values (median / most frequent).")
    print("- Keep 'unknown' as its own category.")
    print("- Scale numerical features; one-hot encode categorical features.")
    print("- Use class weights for the imbalance; judge models by F1 of 'yes'.")
    print("- Exclude 'duration' (known only after the call -> data leakage).")
