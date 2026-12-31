
import os
import pandas as pd
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from src.data_loading import load_data
from src.preprocessing import prepare_data

def get_models(positive_weight):
    models = {
        "Logistic Regression Default": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),
        "Logistic Regression Weighted": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),
        "Decision Tree Default": DecisionTreeClassifier(
            random_state=42
        ),
        "Decision Tree Weighted": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42
        ),
        "Random Forest Default": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),
        "Random Forest Weighted": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "SVM Default": SVC(
            probability=True,
            random_state=42
        ),
        "SVM Weighted": SVC(
            class_weight="balanced",
            probability=True,
            random_state=42
        ),
        "XGBoost Default": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        ),
        "XGBoost Weighted": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            scale_pos_weight=positive_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    }
    return models

def train_and_evaluate():
    os.makedirs("outputs/confusion_matrices", exist_ok=True)

    df = load_data()
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)

    positive_weight = (y_train == 0).sum() / (y_train == 1).sum()

    print("\nXGBOOST POSITIVE CLASS WEIGHT:", positive_weight)

    models = get_models(positive_weight)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    test_results = []
    cv_results = []

    for name, model in models.items():
        print("\nTRAINING:", name)

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1
        )

        cv_row = {"Model": name}

        for metric in scoring:
            cv_row[f"{metric}_mean"] = scores[f"test_{metric}"].mean()
            cv_row[f"{metric}_std"] = scores[f"test_{metric}"].std()

        cv_results.append(cv_row)

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)
        roc_auc = roc_auc_score(y_test, probabilities)

        matrix = confusion_matrix(y_test, predictions)

        tn, fp, fn, tp = matrix.ravel()

        print("\nTEST METRICS")
        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1:", f1)
        print("ROC-AUC:", roc_auc)

        print("\nCONFUSION MATRIX")
        print(matrix)

        print("\nTN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)

        test_results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ROC_AUC": roc_auc,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

        matrix_df = pd.DataFrame(
            matrix,
            index=["Actual_No", "Actual_Yes"],
            columns=["Predicted_No", "Predicted_Yes"]
        )

        filename = name.lower().replace(" ", "_") + ".csv"
        matrix_df.to_csv(
            f"outputs/confusion_matrices/{filename}"
        )

    test_df = pd.DataFrame(test_results)
    cv_df = pd.DataFrame(cv_results)

    test_df.to_csv("outputs/model_results.csv", index=False)
    cv_df.to_csv("outputs/cv_results.csv", index=False)

    print("\nFINAL TEST RESULTS")
    print(test_df.round(4).to_string(index=False))

    print("\nCROSS-VALIDATION RESULTS")
    print(cv_df.round(4).to_string(index=False))

if __name__ == "__main__":
    train_and_evaluate()
