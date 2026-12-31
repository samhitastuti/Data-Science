
import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.data_loading import load_data
from src.train_models import chronological_split


def create_visualizations():

    df = load_data()

    X_train, X_test, y_train, y_test = chronological_split(df)

    model = joblib.load("models/xgboost_tuned.pkl")

    predictions = model.predict(X_test)

    residuals = y_test - predictions

    print("\nTUNED XGBOOST TEST METRICS")

    print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
    print("MAE:", mean_absolute_error(y_test, predictions))
    print("R2:", r2_score(y_test, predictions))

    os.makedirs("outputs/plots", exist_ok=True)

    # Plot 1: Actual vs Predicted

    plt.figure(figsize=(8, 6))

    plt.scatter(y_test, predictions, alpha=0.4)

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.xlabel("Actual Rentals")
    plt.ylabel("Predicted Rentals")
    plt.title("Actual vs Predicted Bike Rentals")

    plt.tight_layout()

    plt.savefig("outputs/plots/actual_vs_predicted.png")

    plt.close()

    # Plot 2: Residuals by Hour

    residual_data = pd.DataFrame({
        "Hour": X_test["hr"],
        "Residual": residuals
    })

    hourly_residuals = [
        residual_data.loc[
            residual_data["Hour"] == hour,
            "Residual"
        ].values
        for hour in range(24)
    ]

    plt.figure(figsize=(12, 6))

    plt.boxplot(
        hourly_residuals,
        tick_labels=list(range(24))
    )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Hour of Day")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Residual Distribution by Hour")

    plt.tight_layout()

    plt.savefig("outputs/plots/residuals_by_hour.png")

    plt.close()

    # Plot 3: Residuals over Time

    plt.figure(figsize=(12, 6))

    plt.plot(
        range(len(residuals)),
        residuals.values,
        alpha=0.6
    )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Test Record Order")
    plt.ylabel("Residual")
    plt.title("Residuals Over Time")

    plt.tight_layout()

    plt.savefig("outputs/plots/residuals_over_time.png")

    plt.close()

    print("\nPlots saved successfully.")

    print("\nHourly Mean Absolute Error:")

    print(
        residual_data.groupby("Hour")["Residual"]
        .apply(lambda values: np.mean(np.abs(values)))
        .round(2)
    )


if __name__ == "__main__":
    create_visualizations()
