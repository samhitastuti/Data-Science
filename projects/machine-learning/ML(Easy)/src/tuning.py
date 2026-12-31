
import os
import joblib
import pandas as pd

from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from src.data_loading import load_data
from src.train_models import chronological_split, create_models


def tune_models():

    df = load_data()

    X_train, X_test, y_train, y_test = chronological_split(df)

    models = create_models()

    time_split = TimeSeriesSplit(n_splits=5)

    param_grids = {

        "Ridge": {
            "model__alpha": [0.1, 1, 10, 100]
        },

        "Lasso": {
            "model__alpha": [0.001, 0.01, 0.1, 1]
        },

        "Decision Tree": {
            "model__max_depth": [5, 10, 15],
            "model__min_samples_split": [5, 10, 20]
        },

        "Random Forest": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [10, 15],
            "model__min_samples_leaf": [1, 2]
        },

        "XGBoost": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 6]
        }
    }

    results = []

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    for name, parameters in param_grids.items():

        print("\nTuning:", name)

        search = GridSearchCV(
            estimator=models[name],
            param_grid=parameters,
            cv=time_split,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
            verbose=1
        )

        search.fit(X_train, y_train)

        best_model = search.best_estimator_

        best_predictions = best_model.predict(X_test)

        results.append({
            "Model": name,
            "Best_CV_RMSE": -search.best_score_,
            "Test_RMSE": (
                (
                    (y_test - best_predictions) ** 2
                ).mean() ** 0.5
            ),
            "Best_Parameters": str(search.best_params_)
        })

        filename = name.lower().replace(" ", "_")

        joblib.dump(
            best_model,
            f"models/{filename}_tuned.pkl"
        )

        print("Best Parameters:", search.best_params_)
        print("Best CV RMSE:", -search.best_score_)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Test_RMSE"
    )

    print("\nTUNING RESULTS")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        "outputs/tuning_results.csv",
        index=False
    )

    return results_df


if __name__ == "__main__":

    tune_models()

