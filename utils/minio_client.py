import json

from minio import Minio

from config.app_config import get_config


def get_minio_client():
    cfg = get_config()

    try:
        minio_client = Minio(
            endpoint=cfg.minio_endpoint,
            access_key=cfg.minio_access_key,
            secret_key=cfg.minio_secret_key,
            secure=cfg.minio_secure
        )

        if not minio_client.bucket_exists(cfg.minio_bucket):
            minio_client.make_bucket(cfg.minio_bucket)

        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"AWS": ["*"]},
                    "Action": ["s3:GetObject"],
                    "Resource": [f"arn:aws:s3:::{cfg.minio_bucket}/*"]
                }
            ]
        }

        minio_client.set_bucket_policy(cfg.minio_bucket, json.dumps(policy))

    except Exception as e:
        print(e)
        minio_client = None

    return minio_client

