import glob, os
import numpy as np
import pandas as pd

FEATURES = ["ret_1", "ret_5", "ma_ratio", "vol_10", "volu_chg", "oi_chg"]

CLOSE_COLS = ["settle", "last", "close"]
OI_COLS = ["previous day open interest", "open interest"]

def load_all(raw_dir="data/raw") -> pd.DataFrame:
    frames = []
    for f in glob.glob(f"{raw_dir}/CME_NG*.csv"):
        d = pd.read_csv(f)
        d.columns = [c.strip().lower() for c in d.columns]
        d["contract"] = os.path.basename(f)[4:-4]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)

def _first_available(df, candidates, name):
    cols = [c for c in candidates if c in df.columns]
    if not cols:
        raise KeyError(f"No {name} column found. Columns are: {list(df.columns)}")
    return df[cols].bfill(axis=1).iloc[:, 0]

def build_continuous(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per contract per day -> keep the highest-volume contract each day."""
    df = pd.DataFrame({
        "date": pd.to_datetime(raw["date"]),
        "close": _first_available(raw, CLOSE_COLS, "close/settle"),
        "volume": raw["volume"],
        "open_interest": _first_available(raw, OI_COLS, "open interest"),
    })
    df = df.dropna(subset=["close", "volume"])
    df = (df.sort_values(["date", "volume"])
            .groupby("date").tail(1)
            .sort_values("date").reset_index(drop=True))
    return df

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ret_1"] = df.close.pct_change()
    df["ret_5"] = df.close.pct_change(5)
    df["ma_ratio"] = df.close.rolling(5).mean() / df.close.rolling(20).mean()
    df["vol_10"] = df.ret_1.rolling(10).std()
    df["volu_chg"] = df.volume.pct_change()
    df["oi_chg"] = df.open_interest.pct_change()
    df["target"] = (df.close.shift(-1) > df.close).astype(int)
    return df.replace([np.inf, -np.inf], np.nan).dropna()