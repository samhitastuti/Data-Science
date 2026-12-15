import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from src.features import load_all, build_continuous, make_features, FEATURES

# ---------- data ----------
raw = load_all()
df = make_features(build_continuous(raw))
df.to_csv("data/processed/features.csv", index=False)

split = int(len(df) * 0.8)          # time-based split, no shuffling
train, test = df.iloc[:split], df.iloc[split:]

# ---------- experiment ----------
mlflow.set_experiment("ng-direction")

configs = [
    {"n_estimators": 100, "max_depth": 3},
    {"n_estimators": 200, "max_depth": 5},
    {"n_estimators": 300, "max_depth": 8},
]

best_acc, best_model = -1, None

for params in configs:
    with mlflow.start_run():
        model = RandomForestClassifier(**params, random_state=42)
        model.fit(train[FEATURES], train["target"])

        train_acc = accuracy_score(train["target"], model.predict(train[FEATURES]))
        test_acc = accuracy_score(test["target"], model.predict(test[FEATURES]))

        # parameters
        mlflow.log_params(params)
        mlflow.log_param("split", "80/20 time-based")
        mlflow.log_param("n_features", len(FEATURES))

        # metrics
        mlflow.log_metric("train_accuracy", train_acc)
        mlflow.log_metric("accuracy", test_acc)

        # artifact: the model itself
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        print(params, "| train:", round(train_acc, 4), "| test:", round(test_acc, 4))

        if test_acc > best_acc:
            best_acc, best_model = test_acc, model

# ---------- save the best one for the API ----------
joblib.dump(best_model, "models/model.joblib")
print("best test accuracy:", round(best_acc, 4), "-> saved models/model.joblib")