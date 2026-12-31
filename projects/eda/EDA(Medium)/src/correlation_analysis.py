
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.stats import pearsonr

from src.data_loading import load_data


def analyse_correlations(df):

    numeric_df = df.select_dtypes(
        include=["int64", "float64"]
    ).copy()

    correlation_matrix = numeric_df.corr(method="pearson")

    print("\nCORRELATION MATRIX")
    print(correlation_matrix.round(3))

    results = []

    columns = numeric_df.columns

    for i in range(len(columns)):

        for j in range(i + 1, len(columns)):

            col1 = columns[i]
            col2 = columns[j]

            r, p_value = pearsonr(
                numeric_df[col1],
                numeric_df[col2]
            )

            results.append({
                "Feature_1": col1,
                "Feature_2": col2,
                "Correlation": r,
                "P_Value": p_value
            })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Correlation",
        key=lambda values: values.abs(),
        ascending=False
    )

    print("\nHIGHLY CORRELATED PAIRS (|r| >= 0.80)")

    high_corr = results_df[
        results_df["Correlation"].abs() >= 0.80
    ]

    if high_corr.empty:
        print("No highly correlated pairs found.")
    else:
        print(high_corr.to_string(index=False))

    return correlation_matrix, results_df


def plot_correlation_matrix(correlation_matrix):

    os.makedirs("outputs/plots", exist_ok=True)

    plt.figure(figsize=(13, 9))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        center=0
    )

    plt.title("Feature Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        "outputs/plots/correlation_heatmap.png"
    )

    plt.close()


if __name__ == "__main__":

    df = load_data()

    correlation_matrix, results_df = analyse_correlations(df)

    plot_correlation_matrix(correlation_matrix)

    results_df.to_csv(
        "outputs/correlation_results.csv",
        index=False
    )
