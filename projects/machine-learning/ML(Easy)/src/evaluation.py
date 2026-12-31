
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.train_models import train_models


def calculate_metrics(actual, predicted):

    mse = mean_squared_error(actual, predicted)

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(actual, predicted)

    r2 = r2_score(actual, predicted)

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    }


def evaluate_models():

    models, X_train, X_test, y_train, y_test = train_models()

    results = []

    for name, pipeline in models.items():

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
            "Train_MSE": train_metrics["MSE"],
            "Train_RMSE": train_metrics["RMSE"],
            "Train_MAE": train_metrics["MAE"],
            "Train_R2": train_metrics["R2"],
            "Test_MSE": test_metrics["MSE"],
            "Test_RMSE": test_metrics["RMSE"],
            "Test_MAE": test_metrics["MAE"],
            "Test_R2": test_metrics["R2"]
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Test_RMSE"
    )

    print("\nMODEL EVALUATION RESULTS")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        "outputs/time_based_model_comparison.csv",
        index=False
    )

    return results_df


if __name__ == "__main__":

    evaluate_models()
