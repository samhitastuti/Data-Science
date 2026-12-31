
import pandas as pd

CATEGORICAL_COLUMNS = [
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "Month",
    "VisitorType",
    "Weekend"
]

DURATION_COLUMNS = [
    "Administrative_Duration",
    "Informational_Duration",
    "ProductRelated_Duration"
]


def preprocess_data(df):

    df = df.copy()

    for column in CATEGORICAL_COLUMNS:
        df[column] = df[column].astype("category")

    df["Revenue"] = df["Revenue"].astype(bool)

    return df


def analyse_skew(df):

    results = []

    for column in DURATION_COLUMNS:

        raw_skew = df[column].skew()

        log_values = df[column].apply(
            lambda value: __import__("numpy").log1p(value)
        )

        log_skew = log_values.skew()

        results.append({
            "Feature": column,
            "Raw_Skew": raw_skew,
            "Log1p_Skew": log_skew
        })

    results_df = pd.DataFrame(results)

    print("\nSKEWNESS COMPARISON")
    print(results_df.to_string(index=False))

    return results_df


def plot_duration_distributions(df):

    import os
    import numpy as np
    import matplotlib.pyplot as plt

    os.makedirs("outputs/plots", exist_ok=True)

    for column in DURATION_COLUMNS:

        raw_values = df[column]

        log_values = np.log1p(raw_values)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].hist(raw_values, bins=40)
        axes[0].set_title(f"{column} - Raw")
        axes[0].set_xlabel("Duration")
        axes[0].set_ylabel("Frequency")

        axes[1].hist(log_values, bins=40)
        axes[1].set_title(f"{column} - Log1p")
        axes[1].set_xlabel("Log1p Duration")
        axes[1].set_ylabel("Frequency")

        plt.tight_layout()

        filename = column.lower() + "_skew.png"

        plt.savefig(f"outputs/plots/{filename}")

        plt.close()
        
if __name__ == "__main__":

    from src.data_loading import load_data

    df = load_data()

    df = preprocess_data(df)

    print("\nUPDATED DATA TYPES")
    print(df.dtypes)

    analyse_skew(df)

    plot_duration_distributions(df)