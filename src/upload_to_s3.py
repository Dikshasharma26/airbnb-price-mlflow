"""Step 1 - upload the raw Airbnb dataset to an AWS S3 bucket.

Usage (from the repository root):
    python -m src.upload_to_s3 --file data/raw/AB_NYC_2019.csv
    python -m src.upload_to_s3 --file data/raw/AB_NYC_2019.csv --create-bucket

AWS credentials are read by boto3 from `aws configure`, environment variables
(AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY) or an IAM role. Never hard-code keys.
"""
import argparse
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from src import config


def bucket_exists(s3, bucket: str) -> bool:
    try:
        s3.head_bucket(Bucket=bucket)
        return True
    except ClientError:
        return False


def create_bucket(s3, bucket: str, region: str) -> None:
    """Create a bucket (us-east-1 must NOT pass a LocationConstraint)."""
    if region == "us-east-1":
        s3.create_bucket(Bucket=bucket)
    else:
        s3.create_bucket(
            Bucket=bucket,
            CreateBucketConfiguration={"LocationConstraint": region},
        )
    print(f"Created bucket s3://{bucket} in {region}")


def upload_file(file_path: Path, bucket: str, key: str, region: str,
                create: bool = False) -> str:
    s3 = boto3.client("s3", region_name=region)

    if not bucket_exists(s3, bucket):
        if not create:
            raise SystemExit(
                f"Bucket '{bucket}' not found. Create it in the AWS console "
                "or rerun with --create-bucket."
            )
        create_bucket(s3, bucket, region)

    s3.upload_file(str(file_path), bucket, key)

    # verify the upload
    head = s3.head_object(Bucket=bucket, Key=key)
    size_mb = head["ContentLength"] / 1_048_576
    uri = f"s3://{bucket}/{key}"
    print(f"Uploaded {file_path.name} -> {uri} ({size_mb:.2f} MB)")
    return uri


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload raw data to S3")
    parser.add_argument("--file", required=True, type=Path,
                        help="Path to the local CSV file")
    parser.add_argument("--bucket", default=config.S3_BUCKET)
    parser.add_argument("--key", default=config.S3_KEY)
    parser.add_argument("--region", default=config.AWS_REGION)
    parser.add_argument("--create-bucket", action="store_true",
                        help="Create the bucket if it does not exist")
    args = parser.parse_args()

    if not args.file.exists():
        raise SystemExit(f"File not found: {args.file}")
    upload_file(args.file, args.bucket, args.key, args.region, args.create_bucket)


if __name__ == "__main__":
    main()
