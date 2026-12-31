
import os
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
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

def run_baseline():
    df = load_data()
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)

    model = DummyClassifier(strategy="most_frequent")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nMAJORITY CLASS BASELINE")
    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions, zero_division=0))
    print("Recall:", recall_score(y_test, predictions, zero_division=0))
    print("F1 Score:", f1_score(y_test, predictions, zero_division=0))

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, predictions))

    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_test, predictions, zero_division=0))

    print("\nROC-AUC: Not defined for constant predictions")

if __name__ == "__main__":
    run_baseline()
