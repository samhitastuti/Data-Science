
import os
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from src.data_loading import load_data
from src.preprocessing import prepare_data

def tune_models():
    os.makedirs("outputs", exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)

    positive_weight = (y_train == 0).sum() / (y_train == 1).sum()

    models = {
        "Logistic Regression Weighted": (
            LogisticRegression(
                class_weight="balanced",
                max_iter=3000,
                random_state=42
            ),
            {
                "model__C": [0.001, 0.01, 0.1, 0.5, 1, 2, 5, 10, 20]
            },
            9
        ),
        "XGBoost Weighted": (
            XGBClassifier(
                eval_metric="logloss",
                random_state=42,
                n_jobs=1
            ),
            {
                "model__n_estimators": [100, 200, 300, 400, 500],
                "model__max_depth": [2, 3, 4, 5, 6],
                "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "model__subsample": [0.7, 0.8, 0.9, 1.0],
                "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
                "model__min_child_weight": [1, 3, 5],
                "model__scale_pos_weight": [
                    1, 2, positive_weight, 3.5, 4
                ]
            },
            20
        )
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []
    best_score = -1
    best_model_name = None
    best_pipeline = None

    for name, (model, parameters, iterations) in models.items():
        print("\nTUNING:", name)

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=parameters,
            n_iter=iterations,
            scoring="f1",
            cv=cv,
            random_state=42,
            n_jobs=-1,
            refit=True,
            verbose=1
        )

        search.fit(X_train, y_train)

        print("\nBEST CV F1:", search.best_score_)
        print("\nBEST PARAMETERS:")
        print(search.best_params_)

        results.append({
            "Model": name,
            "Best_CV_F1": search.best_score_,
            "Best_Parameters": str(search.best_params_)
        })

        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_model_name = name
            best_pipeline = search.best_estimator_

    results_df = pd.DataFrame(results)
    results_df.to_csv("outputs/tuning_results.csv", index=False)

    print("\nTUNING COMPARISON")
    print(results_df.to_string(index=False))

    print("\nSELECTED MODEL:", best_model_name)
    print("BEST CV F1:", best_score)

    predictions = best_pipeline.predict(X_test)
    probabilities = best_pipeline.predict_proba(X_test)[:, 1]

    matrix = confusion_matrix(y_test, predictions)
    tn, fp, fn, tp = matrix.ravel()

    print("\nTUNED MODEL TEST METRICS")
    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions))
    print("Recall:", recall_score(y_test, predictions))
    print("F1:", f1_score(y_test, predictions))
    print("ROC-AUC:", roc_auc_score(y_test, probabilities))

    print("\nCONFUSION MATRIX")
    print(matrix)

    print("\nTN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)

    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_test, predictions))

    joblib.dump(best_pipeline, "outputs/best_model.joblib")

    print("\nBEST MODEL SAVED TO outputs/best_model.joblib")

if __name__ == "__main__":
    tune_models()
