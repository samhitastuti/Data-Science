
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from src.data_loading import load_data

NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay"
]

def plot_buyer_comparisons(df):
    os.makedirs("outputs/plots", exist_ok=True)

    for feature in NUMERIC_FEATURES:
        plt.figure(figsize=(8, 5))

        plot_data = df[[feature, "Revenue"]].copy()
        plot_data["Revenue"] = plot_data["Revenue"].map({
            False: "Non-buyer",
            True: "Buyer"
        })

        sns.boxplot(
            data=plot_data,
            x="Revenue",
            y=feature
        )

        plt.title(f"{feature}: Buyer vs Non-buyer")
        plt.xlabel("Visitor Group")
        plt.ylabel(feature)
        plt.tight_layout()
        plt.savefig(f"outputs/plots/{feature.lower()}_comparison.png")
        plt.close()

def plot_effect_sizes(df):
    results = []

    buyers = df[df["Revenue"] == True]
    non_buyers = df[df["Revenue"] == False]

    for feature in NUMERIC_FEATURES:
        u_stat, p_value = mannwhitneyu(
            buyers[feature],
            non_buyers[feature],
            alternative="two-sided"
        )

        n1 = len(buyers)
        n2 = len(non_buyers)

        rank_biserial = (2 * u_stat) / (n1 * n2) - 1

        results.append({
            "Feature": feature,
            "Rank_Biserial": rank_biserial
        })

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        "Rank_Biserial",
        key=abs,
        ascending=True
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=results_df,
        x="Rank_Biserial",
        y="Feature"
    )

    plt.axvline(0, linestyle="--")
    plt.title("Effect Size: Numerical Features vs Revenue")
    plt.xlabel("Rank-Biserial Correlation")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig("outputs/plots/numeric_effect_sizes.png")
    plt.close()

    print("\nEFFECT SIZE SUMMARY")
    print(results_df.to_string(index=False))

if __name__ == "__main__":
    df = load_data()
    plot_buyer_comparisons(df)
    plot_effect_sizes(df)
    print("\nVISUALIZATIONS GENERATED SUCCESSFULLY")
