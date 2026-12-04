
"""
Amazon Last-Mile Routing Dataset Downloader
Source: AWS Registry of Open Data

Downloads the dataset anonymously using Boto3.
AWS credentials and AWS CLI are not required.
"""

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from pathlib import Path
import logging
import sys


# ==========================================================
# CONFIGURATION
# ==========================================================

BUCKET_NAME = "amazon-last-mile-challenges"

S3_PREFIX = "almrrc2021/"

BASE_DIR = Path(__file__).resolve().parent

DOWNLOAD_DIR = BASE_DIR / "data" / "raw"


# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ==========================================================
# AWS S3 CLIENT
# ==========================================================

def create_s3_client():

    return boto3.client(
        "s3",
        region_name="us-west-2",
        config=Config(
            signature_version=UNSIGNED
        )
    )


# ==========================================================
# DOWNLOAD DATASET
# ==========================================================

def download_dataset():

    try:

        DOWNLOAD_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        logger.info("Starting Amazon dataset download")

        logger.info(f"S3 Bucket: {BUCKET_NAME}")

        logger.info(f"S3 Prefix: {S3_PREFIX}")

        logger.info(f"Destination: {DOWNLOAD_DIR}")

        s3 = create_s3_client()

        paginator = s3.get_paginator(
            "list_objects_v2"
        )

        total_files = 0
        downloaded_files = 0
        skipped_files = 0
        total_bytes = 0

        for page in paginator.paginate(
            Bucket=BUCKET_NAME,
            Prefix=S3_PREFIX
        ):

            objects = page.get("Contents", [])

            for obj in objects:

                key = obj["Key"]

                if key.endswith("/"):

                    continue

                relative_path = key[len(S3_PREFIX):]

                local_file = DOWNLOAD_DIR / relative_path

                local_file.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                file_size = obj["Size"]

                total_files += 1

                # Skip files already downloaded completely.
                if (
                    local_file.exists()
                    and local_file.stat().st_size == file_size
                ):

                    skipped_files += 1

                    logger.info(
                        f"SKIPPED: {relative_path}"
                    )

                    continue

                logger.info(
                    f"DOWNLOADING: {relative_path}"
                )

                s3.download_file(
                    BUCKET_NAME,
                    key,
                    str(local_file)
                )

                downloaded_files += 1

                total_bytes += file_size

        logger.info("=" * 60)

        logger.info("DATASET DOWNLOAD COMPLETED")

        logger.info(f"Files discovered: {total_files}")

        logger.info(f"Files downloaded: {downloaded_files}")

        logger.info(f"Files skipped: {skipped_files}")

        logger.info(
            f"Downloaded size: {total_bytes / (1024**3):.2f} GB"
        )

        logger.info(f"Dataset location: {DOWNLOAD_DIR}")

        logger.info("=" * 60)

    except Exception:

        logger.exception(
            "DATASET DOWNLOAD FAILED"
        )

        raise


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    download_dataset()
