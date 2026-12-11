from pathlib import Path

# Paths. The repo root is derived from this file (src/favorita/config.py), so
# scripts, tests and notebooks resolve the same paths from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"  # generated feature files
CONFIG_DIR = PROJECT_ROOT / "config"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
RUNS_DIR = ARTIFACTS_DIR / "runs"
FORECASTS_DIR = ARTIFACTS_DIR / "forecasts"  # written by `favorita predict`, served by the API
CONFIG_VERSION = "v1"

# Raw dataset files
TRAIN_PATH = RAW_DATA_DIR / "train.csv"
TEST_PATH = RAW_DATA_DIR / "test.csv"
OIL_PATH = RAW_DATA_DIR / "oil.csv"
HOLIDAYS_PATH = RAW_DATA_DIR / "holidays_events.csv"
STORES_PATH = RAW_DATA_DIR / "stores.csv"
TRANSACTIONS_PATH = RAW_DATA_DIR / "transactions.csv"

# Column names
DATE_COL = "date"
TARGET_COL = "sales"
KEY_COLS = [DATE_COL, "store_nbr", "family"]
ID_COLUMNS = ["date", "store_nbr", "family"]
PREDICTION_COLUMNS = ["fold_id", "model_name", "date", "store_nbr", "family", "y_true", "y_pred", "y_pred_clipped"]
PRIMARY_METRIC = ["rmsle", "mae", "rmse", "bias"]
GROUP_COLS = [
    "store_nbr",
    "family",
]


# Validation settings
HORIZON = 16  # Kaggle test set: 2017-08-16 .. 2017-08-31
N_SPLITS = 5
GAP = 0
RANDOM_SEED = 42

# Model settings
N_JOBS = 10

# Baseline model
BASELINE_NAMES = [
    "global_mean",
    "naive",
    "lag_7",
    "lag_14",
    "lag_28",
    "seasonal_average",
    "store_family_mean",
]

SEASONAL_WINDOW = 4 # seasonal average uses the 4 most recent same-weekday observations


