"""Private sample and result transfer through the run's temporary S3 bucket."""

import hashlib
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from . import RunError
from .artifacts import collect_result


class Transfer:
    def __init__(self, region: str | None):
        session = boto3.Session(region_name=region)
        if session.get_credentials() is None:
            raise RunError("Configure AWS credentials before running.")
        self.region = session.region_name or "eu-west-2"
        self.client = session.client(
            "s3",
            region_name=self.region,
            config=Config(
                signature_version="s3v4",
                connect_timeout=10,
                read_timeout=10,
                retries={"mode": "standard", "total_max_attempts": 3},
                s3={"addressing_style": "virtual", "us_east_1_regional_endpoint": "regional"},
            ),
        )

    def result_links(self, bucket: str, seconds: int, refresh: bool) -> dict:
        links = {
            "result_url": self.client.generate_presigned_url(
                "put_object",
                Params={"Bucket": bucket, "Key": "result.json", "ContentType": "application/json"},
                ExpiresIn=seconds,
            ),
        }
        if refresh:
            links["refresh_url"] = self.client.generate_presigned_url(
                "get_object", Params={"Bucket": bucket, "Key": "links.json"}, ExpiresIn=seconds
            )
            self.client.put_object(Bucket=bucket, Key="links.json", Body=json.dumps(links).encode())
        return links

    def prepare(
        self, bucket: str, sample: Path | None, run_id: str, seconds: int, *, check: str = "cuda"
    ) -> dict:
        run_config = {
            "run_id": run_id,
            "hold_seconds": seconds,
            **self.result_links(bucket, seconds, check == "judge"),
        }
        if sample is not None:
            data = sample.read_bytes()
            self.client.put_object(Bucket=bucket, Key=sample.name, Body=data)
            run_config["sample_sha256"] = hashlib.sha256(data).hexdigest()
            run_config["sample_url"] = self.client.generate_presigned_url(
                "get_object", Params={"Bucket": bucket, "Key": sample.name}, ExpiresIn=seconds
            )
        return run_config

    def collect(
        self, bucket: str, directory: Path, run_id: str, deadline: float, *, check: str = "cuda"
    ) -> Path:
        next_refresh = 0
        while time.monotonic() < deadline:
            if check == "judge" and time.monotonic() >= next_refresh:
                # AWS login sessions rotate. A presigned URL expires with the
                # credentials that signed it even when its requested TTL is longer.
                self.result_links(bucket, max(1, math.ceil(deadline - time.monotonic())), True)
                next_refresh = time.monotonic() + 60
            try:
                response = self.client.get_object(Bucket=bucket, Key="result.json")
            except ClientError as error:
                if error.response["Error"]["Code"] not in {"NoSuchKey", "404"}:
                    raise
                time.sleep(min(5, max(0, deadline - time.monotonic())))
                continue
            with response["Body"] as body:
                if check in {"validation", "judge"}:
                    # Full-split reports grow with the dataset, unlike smoke checks.
                    with tempfile.TemporaryFile(dir=directory) as payload:
                        shutil.copyfileobj(body, payload)
                        payload.seek(0)
                        return collect_result(payload, directory, run_id, check)
                return collect_result(body, directory, run_id, check)
        raise RunError("The container did not return a result within the rental time limit.")


STORAGE_ERRORS = (BotoCoreError, ClientError)
