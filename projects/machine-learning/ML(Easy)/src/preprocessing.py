
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

CATEGORICAL_FEATURES = [
    "hr",
    "mnth",
    "weekday",
    "season",
    "weathersit"
]

NUMERICAL_FEATURES = [
    "yr",
    "holiday",
    "workingday",
    "temp",
    "atemp",
    "hum",
    "windspeed"
]

def prepare_features(df):
    df = df.copy()

    X = df.drop(
        columns=[
            "cnt",
            "casual",
            "registered",
            "instant",
            "dteday"
        ]
    )

    y = df["cnt"]

    return X, y


def create_preprocessor():

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore"
    )

    numerical_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES
            ),
            (
                "numerical",
                numerical_transformer,
                NUMERICAL_FEATURES
            )
        ]
    )

    return preprocessor


if __name__ == "__main__":
    from src.data_loading import load_data

    df = load_data()

    X, y = prepare_features(df)

    preprocessor = create_preprocessor()

    print("Feature Shape:", X.shape)
    print("Target Shape:", y.shape)

    print("\nCategorical Features:")
    print(CATEGORICAL_FEATURES)

    print("\nNumerical Features:")
    print(NUMERICAL_FEATURES)

    transformed = preprocessor.fit_transform(X)

    print("\nTransformed Feature Shape:")
    print(transformed.shape)
