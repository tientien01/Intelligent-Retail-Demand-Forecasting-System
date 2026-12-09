
import pandas as pd
import numpy as np
from pathlib import Path

def load_frozen_features(feature_path: Path) -> pd.DataFrame:
    """Load feature data từ file parquet."""
    if not feature_path.exists():
        raise FileNotFoundError(f"Feature file not found: {feature_path}")
    features_frozen_df = pd.read_parquet(feature_path)
    if features_frozen_df.empty:
        raise ValueError("Frozen feature DataFrame is empty.")
    return features_frozen_df

def optimize_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Tối ưu RAM: Downcast các cột float64 -> float32 và int64 -> int32."""
    float_cols = df.select_dtypes(include=['float64']).columns
    int_cols = df.select_dtypes(include=['int64']).columns
    df[float_cols] = df[float_cols].astype(np.float32)
    df[int_cols] = df[int_cols].astype(np.int32)
    return df