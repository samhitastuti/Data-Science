
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split

from src.data_loading import load_data
from src.preprocessing import prepare_features, create_preprocessor

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

def chronological_split(df):

    X, y = prepare_features(df)

    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    return X_train, X_test, y_train, y_test


def create_models():

    preprocessor = create_preprocessor()

    models = {
        "Mean Baseline": DummyRegressor(
            strategy="mean"
        ),

        "Linear Regression": LinearRegression(),

        "Ridge": Ridge(
            alpha=1.0
        ),

        "Lasso": Lasso(
            alpha=0.01,
            max_iter=10000
        ),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=15,
            min_samples_split=10,
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            random_state=42,
            objective="reg:squarederror",
            n_jobs=-1
        )
    }

    pipelines = {}

    for name, model in models.items():

        pipelines[name] = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model)
            ]
        )

    return pipelines

"""
def create_models():

    preprocessor = create_preprocessor()

    models = {
        "Mean Baseline": DummyRegressor(
            strategy="mean"
        ),

        "Linear Regression": LinearRegression(),

        "Ridge": Ridge(
            alpha=1.0
        ),

        "Lasso": Lasso(
            alpha=0.01,
            max_iter=10000
        ),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=15,
            min_samples_split=10,
            random_state=42
        )
    }

    pipelines = {}

    for name, model in models.items():

        pipelines[name] = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model)
            ]
        )

    return pipelines

"""

def train_models():

    df = load_data()

    X_train, X_test, y_train, y_test = chronological_split(df)

    models = create_models()

    for name, pipeline in models.items():

        pipeline.fit(X_train, y_train)

        train_predictions = pipeline.predict(X_train)
        test_predictions = pipeline.predict(X_test)

        print("\nModel:", name)
        print("Training predictions:", train_predictions[:5])
        print("Testing predictions:", test_predictions[:5])

    return models, X_train, X_test, y_train, y_test


if __name__ == "__main__":

    train_models()
