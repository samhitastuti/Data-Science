import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from src.features import load_all, build_continuous, make_features, FEATURES

raw = load_all()
df = make_features(build_continuous(raw))
df.to_csv("data/processed/features.csv", index=False)
print("rows:", len(df), "| date range:", df.date.min().date(), "to", df.date.max().date())

split = int(len(df) * 0.8)          # time-based split, no shuffling
train, test = df.iloc[:split], df.iloc[split:]

model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
model.fit(train[FEATURES], train["target"])

acc = accuracy_score(test["target"], model.predict(test[FEATURES]))
print("test accuracy:", round(acc, 4))

joblib.dump(model, "models/model.joblib")
print("saved models/model.joblib")