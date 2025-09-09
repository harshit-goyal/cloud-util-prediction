import pandas as pd
import numpy as np

def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def preprocess(df: pd.DataFrame, target: str, id_cols=None):
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")
    y = df[target].astype(float)

    drop_cols = list(id_cols) if id_cols else []

    X = df.drop(columns=[target] + [c for c in drop_cols if c in df.columns], errors='ignore')
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    for c in cat_cols:
        X[c] = X[c].astype('category').cat.codes
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    return X, y, num_cols, cat_cols
