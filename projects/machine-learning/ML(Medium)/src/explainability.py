
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

def explain_model():
    os.makedirs("outputs/plots", exist_ok=True)

    pipeline = joblib.load("outputs/best_model.joblib")

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    importances = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nTOP 20 IMPORTANT FEATURES")
    print(importance_df.head(20).to_string(index=False))

    importance_df.to_csv(
        "outputs/feature_importance.csv",
        index=False
    )

    top_features = importance_df.head(20).sort_values(
        by="Importance"
    )

    plt.figure(figsize=(10, 8))
    plt.barh(
        top_features["Feature"],
        top_features["Importance"]
    )
    plt.xlabel("Feature Importance")
    plt.ylabel("Features")
    plt.title("Top 20 Features Influencing Customer Churn")
    plt.tight_layout()
    plt.savefig(
        "outputs/plots/feature_importance.png",
        dpi=300
    )
    plt.show()

    print("\nFEATURE IMPORTANCE SAVED")
    print("outputs/feature_importance.csv")
    print("outputs/plots/feature_importance.png")

if __name__ == "__main__":
    explain_model()
