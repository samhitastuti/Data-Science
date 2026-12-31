
import os
import pandas as pd

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    return df

def inspect_data(df):
    print("\nDATASET SHAPE")
    print(df.shape)

    print("\nFIRST FIVE RECORDS")
    print(df.head())

    print("\nDATA TYPES")
    print(df.dtypes)

    print("\nMISSING VALUES")
    print(df.isnull().sum())

    print("\nDUPLICATE ROWS")
    print(df.duplicated().sum())

    print("\nNUMERICAL SUMMARY")
    print(df.describe())

    print("\nCATEGORICAL SUMMARY")
    print(df.describe(include="object"))

    print("\nCHURN DISTRIBUTION")
    print(df["Churn"].value_counts())

    print("\nCHURN PERCENTAGE")
    print(df["Churn"].value_counts(normalize=True) * 100)

def analyse_total_charges(df):
    print("\nTOTALCHARGES DATA TYPE")
    print(df["TotalCharges"].dtype)

    blank_mask = df["TotalCharges"].astype(str).str.strip().eq("")
    print("\nBLANK TOTALCHARGES RECORDS:", blank_mask.sum())

    missing_customers = df.loc[blank_mask].copy()

    print("\nCUSTOMERS WITH BLANK TOTALCHARGES")
    print(missing_customers[
        ["customerID", "tenure", "MonthlyCharges", "Contract", "Churn"]
    ].to_string(index=False))

    if not missing_customers.empty:
        print("\nTENURE DISTRIBUTION")
        print(missing_customers["tenure"].value_counts())

        print("\nCONTRACT DISTRIBUTION")
        print(missing_customers["Contract"].value_counts())

        print("\nCHURN DISTRIBUTION")
        print(missing_customers["Churn"].value_counts())

        print("\nMONTHLY CHARGES SUMMARY")
        print(missing_customers["MonthlyCharges"].describe())

if __name__ == "__main__":
    df = load_data()
    inspect_data(df)
    analyse_total_charges(df)
