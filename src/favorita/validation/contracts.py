import pandas as pd
from ..config import DATE_COL, TARGET_COL, KEY_COLS

def validate_data_schema(df: pd.DataFrame) -> bool:
    required_cols = KEY_COLS + [TARGET_COL]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    if not pd.api.types.is_datetime64_any_dtype(df[DATE_COL]):
        raise TypeError(f"{DATE_COL} must be datetime.")
    if not pd.api.types.is_numeric_dtype(df[TARGET_COL]):
        raise TypeError(f"{TARGET_COL} must be numeric.")
    return True

def build_validation_folds(df: pd.DataFrame, n_folds: int, horizon_days: int, gap_days: int = 0) -> pd.DataFrame:
    """Build rolling-origin fold boundaries that end at the last date in ``df``."""
    dates = df[DATE_COL]
    data_start_date = dates.min()
    data_end_date = dates.max()
    total_validation_days = n_folds * horizon_days
    validation_start_date = data_end_date - pd.Timedelta(days=total_validation_days - 1)
    
    fold_records = []
    for fold_id in range(1, n_folds + 1):
        valid_start = validation_start_date + pd.Timedelta(days=(fold_id - 1) * horizon_days)
        valid_end = valid_start + pd.Timedelta(days=horizon_days - 1)
        train_end = valid_start - pd.Timedelta(days=gap_days + 1)
        fold_records.append({
            "fold_id": fold_id,
            "train_start": data_start_date,
            "train_end": train_end,
            "valid_start": valid_start,
            "valid_end": valid_end
        })
    return pd.DataFrame(fold_records)


def build_fold_indices(
    df,
    fold_table
) -> dict:
    """
    Build row indices for each validation fold.
    """
    fold_indices_dict = {}

    dates = df[DATE_COL]

    for _, fold in fold_table.iterrows():
        fold_id = fold["fold_id"]

        train_mask = (
            (dates >= fold["train_start"]) & 
            (dates <= fold["train_end"])
        )

        valid_mask = (
            (dates >= fold["valid_start"]) &
            (dates <= fold["valid_end"])
        )

        train_indices = df.index[train_mask].to_numpy()
        valid_indices = df.index[valid_mask].to_numpy()

        fold_indices_dict[fold_id] = {
            "train": train_indices,
            "valid": valid_indices
        }

    return fold_indices_dict



def get_fold_masks(df: pd.DataFrame, fold_id: int, fold_table: pd.DataFrame):
    fold = fold_table[fold_table["fold_id"] == fold_id].iloc[0]
    dates = df[DATE_COL]
    train_mask = (dates >= fold["train_start"]) & (dates <= fold["train_end"])
    valid_mask = (dates >= fold["valid_start"]) & (dates <= fold["valid_end"])
    return train_mask, valid_mask

def get_fold_data(df: pd.DataFrame, fold_id: int, fold_table: pd.DataFrame):
    train_mask, valid_mask = get_fold_masks(df, fold_id, fold_table)
    return df.loc[train_mask], df.loc[valid_mask]