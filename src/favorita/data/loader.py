
import pandas as pd
import numpy as np
from pathlib import Path

def load_frozen_features(feature_path: Path) -> pd.DataFrame:
    """Load a feature table from a parquet file."""
    if not feature_path.exists():
        raise FileNotFoundError(f"Feature file not found: {feature_path}")
    features_frozen_df = pd.read_parquet(feature_path)
    if features_frozen_df.empty:
        raise ValueError("Frozen feature DataFrame is empty.")
    return features_frozen_df

def optimize_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce memory by downcasting float64 to float32 and int64 to int32, in place."""
    float_cols = df.select_dtypes(include=['float64']).columns
    int_cols = df.select_dtypes(include=['int64']).columns
    df[float_cols] = df[float_cols].astype(np.float32)
    df[int_cols] = df[int_cols].astype(np.int32)
    return df