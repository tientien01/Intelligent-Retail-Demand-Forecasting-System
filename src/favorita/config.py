from pathlib import Path

# Cấu hình đường dẫn
PROJECT_ROOT = Path.cwd().resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CONFIG_DIR = PROJECT_ROOT / "config"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
RUNS_DIR = ARTIFACTS_DIR / "runs"
FROZEN_FEATURE_PATH = DATA_DIR / "train_features_F5.parquet"
CONFIG_VERSION = "v1"

# các file dataset
TRAIN_PATH = RAW_DATA_DIR / "train.csv"
TEST_PATH = RAW_DATA_DIR / "test.csv"
OIL_PATH = RAW_DATA_DIR / "oil.csv"
HOLIDAYS_PATH = RAW_DATA_DIR / "holidays_events.csv"
STORES_PATH = RAW_DATA_DIR / "stores.csv"
TRANSACTIONS_PATH = RAW_DATA_DIR / "transactions.csv"

# Khai báo các cột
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


# Cấu hình model & validation
HORIZON = 15
N_SPLITS = 5
GAP = 0
RANDOM_SEED = 42
FEATURE_VERSION = 'train_features_F5'

# Cấu hình mô hình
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

SEASONAL_WINDOW = 4 # seasonal average sẽ dùng 4 quan sát seasonal gần nhất.


