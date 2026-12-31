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

def analyse_numeric_features(df):
    os.makedirs("outputs/plots", exist_ok=True)
    results = []

    buyers = df[df["Revenue"] == True]
    non_buyers = df[df["Revenue"] == False]

    for feature in NUMERIC_FEATURES:
        buyer_values = buyers[feature].dropna()
        non_buyer_values = non_buyers[feature].dropna()

        statistic, p_value = mannwhitneyu(
            buyer_values,
            non_buyer_values,
            alternative="two-sided"
        )

        n1 = len(buyer_values)
        n2 = len(non_buyer_values)

        effect_size = (2 * statistic) / (n1 * n2) - 1

        buyer_median = buyer_values.median()
        non_buyer_median = non_buyer_values.median()

        results.append({
            "Feature": feature,
            "Buyer_Median": buyer_median,
            "NonBuyer_Median": non_buyer_median,
            "U_Statistic": statistic,
            "P_Value": p_value,
            "Rank_Biserial": effect_size
        })

        print("\nFEATURE:", feature)
        print("Buyer median:", buyer_median)
        print("Non-buyer median:", non_buyer_median)
        print("Mann-Whitney U:", statistic)
        print("P-value:", p_value)
        print("Rank-biserial correlation:", effect_size)

        plt.figure(figsize=(7, 5))
        sns.boxplot(
            data=df,
            x="Revenue",
            y=feature
        )
        plt.title(f"{feature}: Buyers vs Non-buyers")
        plt.xlabel("Revenue (False = No Purchase, True = Purchase)")
        plt.tight_layout()
        plt.savefig(f"outputs/plots/{feature.lower()}_comparison.png")
        plt.close()

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "outputs/numeric_test_results.csv",
        index=False
    )

    print("\nNUMERIC TEST SUMMARY")
    print(results_df.to_string(index=False))

    return results_df

if __name__ == "__main__":
    df = load_data()
    analyse_numeric_features(df)