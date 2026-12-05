"""Step 2 - read the raw dataset from AWS S3 (boto3 or s3fs).

Example:
    from src.data_loader import load_data
    df, source = load_data(source="s3", method="boto3")
"""
import hashlib
import io
from pathlib import Path

import pandas as pd

from src import config


def load_from_s3_boto3(bucket: str, key: str, region: str) -> pd.DataFrame:
    """Download the object with boto3 and parse it with pandas."""
    import boto3

    s3 = boto3.client("s3", region_name=region)
    obj = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(io.BytesIO(obj["Body"].read()))


def load_from_s3_s3fs(bucket: str, key: str) -> pd.DataFrame:
    """Let pandas read the s3:// path directly (requires the s3fs package)."""
    return pd.read_csv(f"s3://{bucket}/{key}")


def file_md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_data(source: str = "s3", method: str = "boto3",
              local_path: Path | None = None,
              cache: bool = True) -> tuple[pd.DataFrame, str]:
    """Return (dataframe, source_uri).

    source="s3"    -> read from config.S3_BUCKET / config.S3_KEY
    source="local" -> read a local CSV (useful offline)
    When reading from S3 a local copy is cached in data/raw/ for reproducibility.
    """
    if source == "s3":
        if method == "s3fs":
            df = load_from_s3_s3fs(config.S3_BUCKET, config.S3_KEY)
        else:
            df = load_from_s3_boto3(config.S3_BUCKET, config.S3_KEY, config.AWS_REGION)
        uri = config.S3_URI
        if cache:
            config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
            df.to_csv(config.LOCAL_RAW_FILE, index=False)
        print(f"Loaded {len(df):,} rows from {uri} using {method}")
        return df, uri

    path = Path(local_path or config.LOCAL_RAW_FILE)
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows from local file {path}")
    return df, str(path)


if __name__ == "__main__":
    data, uri = load_data()
    print(data.head())
    print(data.shape)
