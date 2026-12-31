
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.stats import chi2_contingency

from src.data_loading import load_data


CATEGORICAL_FEATURES = [
    "VisitorType",
    "Weekend",
    "Month"
]


def cramers_v(chi2, n, rows, columns):

    denominator = n * min(rows - 1, columns - 1)

    return (chi2 / denominator) ** 0.5


def analyse_categorical_features(df):

    results = []

    os.makedirs("outputs/plots", exist_ok=True)

    for feature in CATEGORICAL_FEATURES:

        contingency_table = pd.crosstab(
            df[feature],
            df["Revenue"]
        )

        chi2, p_value, dof, expected = chi2_contingency(
            contingency_table
        )

        n = contingency_table.to_numpy().sum()

        rows, columns = contingency_table.shape

        effect_size = cramers_v(
            chi2,
            n,
            rows,
            columns
        )

        print("\nFEATURE:", feature)

        print("\nCONTINGENCY TABLE")
        print(contingency_table)

        print("\nCHI-SQUARE:", chi2)
        print("P-VALUE:", p_value)
        print("DEGREES OF FREEDOM:", dof)
        print("CRAMER'S V:", effect_size)

        print("\nEXPECTED FREQUENCIES")
        print(pd.DataFrame(
            expected,
            index=contingency_table.index,
            columns=contingency_table.columns
        ).round(2))

        results.append({
            "Feature": feature,
            "Chi_Square": chi2,
            "P_Value": p_value,
            "Degrees_of_Freedom": dof,
            "Cramers_V": effect_size
        })

        # Calculate purchase conversion rate

        conversion = pd.crosstab(
            df[feature],
            df["Revenue"],
            normalize="index"
        )

        if True not in conversion.columns:
            conversion[True] = 0

        conversion = conversion.sort_index()

        plt.figure(figsize=(9, 5))

        sns.barplot(
            x=conversion.index.astype(str),
            y=conversion[True].values
        )

        plt.xlabel(feature)
        plt.ylabel("Purchase Conversion Rate")
        plt.title(f"Purchase Conversion by {feature}")
        plt.xticks(rotation=30)

        plt.tight_layout()

        filename = feature.lower() + "_conversion.png"

        plt.savefig(
            f"outputs/plots/{filename}"
        )

        plt.close()

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "outputs/categorical_test_results.csv",
        index=False
    )

    print("\nCHI-SQUARE SUMMARY")
    print(results_df.to_string(index=False))

    return results_df


if __name__ == "__main__":

    df = load_data()

    analyse_categorical_features(df)
