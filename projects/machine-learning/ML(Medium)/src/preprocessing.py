
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

def prepare_data(df):
    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    )

    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    df["Churn"] = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    df = df.drop(columns=["customerID"])

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nPREPROCESSING SUMMARY")
    print("TotalCharges dtype:", df["TotalCharges"].dtype)
    print("Remaining missing TotalCharges:", df["TotalCharges"].isnull().sum())
    print("Total records:", len(df))
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nTRAINING CHURN DISTRIBUTION")
    print(y_train.value_counts())
    print(y_train.value_counts(normalize=True) * 100)

    print("\nTESTING CHURN DISTRIBUTION")
    print(y_test.value_counts())
    print(y_test.value_counts(normalize=True) * 100)

    return X_train, X_test, y_train, y_test, preprocessor

if __name__ == "__main__":
    from src.data_loading import load_data

    df = load_data()
    prepare_data(df)
