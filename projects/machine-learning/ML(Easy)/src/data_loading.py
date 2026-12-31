
import pandas as pd
import os

def load_data(path="data/hour.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    required_columns = [
        "dteday", "hr", "season", "mnth", "weekday",
        "weathersit", "casual", "registered", "cnt"
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["dteday"] = pd.to_datetime(df["dteday"])

    df = df.sort_values(
        ["dteday", "hr"]
    ).reset_index(drop=True)

    return df


def inspect_data(df):
    print("\nDataset Shape:")
    print(df.shape)

    print("\nFirst Five Records:")
    print(df.head())

    print("\nColumn Information:")
    print(df.info())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nStatistical Summary:")
    print(df.describe())

    print("\nTarget Variable Summary:")
    print(df["cnt"].describe())

    print("\nDate Range:")
    print(df["dteday"].min(), "to", df["dteday"].max())


if __name__ == "__main__":
    df = load_data()
    inspect_data(df)
