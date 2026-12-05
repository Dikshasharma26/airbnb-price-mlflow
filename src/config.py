"""Central configuration for the project.

Values can be overridden with environment variables or a `.env` file in the
repository root (see `.env.example`).
"""
import os
from pathlib import Path

try:  # optional: load variables from .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# ---------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT_DIR / "reports"
LOCAL_RAW_FILE = RAW_DATA_DIR / "listings.csv"

# ---------------------------------------------------------------- AWS S3
S3_BUCKET = os.getenv("S3_BUCKET", "your-bucket-name")
S3_KEY = os.getenv("S3_KEY", "airbnb/raw_data/listings.csv")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_URI = f"s3://{S3_BUCKET}/{S3_KEY}"

# ---------------------------------------------------------------- MLflow
# A SQLite backend is used because the Model Registry needs a database store.
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"
)
MLFLOW_ARTIFACT_DIR = ROOT_DIR / "mlruns"
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "airbnb-price-prediction")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "airbnb-price-predictor")

# ---------------------------------------------------------------- modelling
RANDOM_STATE = 42
TEST_SIZE = 0.2
PRICE_MIN = 10              # listings below $10/night are treated as data errors
PRICE_UPPER_QUANTILE = 0.99  # listings above the 99th percentile are removed
MAX_MINIMUM_NIGHTS = 365     # minimum_nights is capped at one year
