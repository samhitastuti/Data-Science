
import os
import pandas as pd


def load_data(path="data/online_shoppers_intention.csv"):

    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    return df


def inspect_data(df):

    print("\nDATASET SHAPE")
    print(df.shape)

    print("\nFIRST FIVE RECORDS")
    print(df.head())

    print("\nDATA TYPES")
    print(df.dtypes)

    print("\nMISSING VALUES")
    print(df.isnull().sum())

    print("\nDUPLICATE ROWS")
    print(df.duplicated().sum())

    print("\nNUMERICAL SUMMARY")
    print(df.describe())

    print("\nCATEGORICAL SUMMARY")
    print(df.describe(include="object"))

    print("\nREVENUE CLASS BALANCE")
    print(df["Revenue"].value_counts())

    print("\nREVENUE CLASS PERCENTAGE")
    print(df["Revenue"].value_counts(normalize=True) * 100)


if __name__ == "__main__":

    df = load_data()

    inspect_data(df)
