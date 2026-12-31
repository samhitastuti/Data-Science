
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.data_loading import load_data
from src.preprocessing import prepare_features
from src.train_models import create_models


def calculate_metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)
    r2 = r2_score(actual, predicted)

    return mse, rmse, mae, r2


def evaluate_random_split():

    df = load_data()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    models = create_models()

    results = []

    for name, pipeline in models.items():

        print("\nTraining:", name)

        pipeline.fit(X_train, y_train)

        train_predictions = pipeline.predict(X_train)
        test_predictions = pipeline.predict(X_test)

        train_metrics = calculate_metrics(
            y_train,
            train_predictions
        )

        test_metrics = calculate_metrics(
            y_test,
            test_predictions
        )

        results.append({
            "Model": name,
            "Train_MSE": train_metrics[0],
            "Train_RMSE": train_metrics[1],
            "Train_MAE": train_metrics[2],
            "Train_R2": train_metrics[3],
            "Test_MSE": test_metrics[0],
            "Test_RMSE": test_metrics[1],
            "Test_MAE": test_metrics[2],
            "Test_R2": test_metrics[3]
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Test_RMSE"
    )

    os.makedirs("outputs", exist_ok=True)

    results_df.to_csv(
        "outputs/random_split_model_comparison.csv",
        index=False
    )

    print("\nRANDOM SPLIT MODEL COMPARISON")
    print(results_df.to_string(index=False))

    return results_df


if __name__ == "__main__":
    evaluate_random_split()
