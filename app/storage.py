"""Reading uploaded sources: from S3 when S3_BUCKET is set, otherwise the local folder."""

from collections.abc import Callable
from pathlib import Path

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from app.config import Settings

MAX_SOURCE_BYTES = 2 * 1024 * 1024

SourceReader = Callable[[str], bytes]


class SourceError(Exception):
    """The uploaded source can't be used; the message is shown to the user."""


def _check_size(data: bytes) -> bytes:
    if len(data) > MAX_SOURCE_BYTES:
        raise SourceError("The uploaded file is larger than 2 MB.")
    return data


def make_s3_reader(bucket: str, region: str, client=None) -> SourceReader:
    # Credentials come from boto3's default chain (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY).
    s3 = client or boto3.client("s3", region_name=region)

    def read(key: str) -> bytes:
        try:
            body = s3.get_object(Bucket=bucket, Key=key)["Body"]
            return _check_size(body.read(MAX_SOURCE_BYTES + 1))
        except ClientError as err:
            code = err.response.get("Error", {}).get("Code", "")
            if code in {"NoSuchKey", "404", "NotFound"}:
                raise SourceError("The uploaded file was not found. Upload it again.") from err
            raise SourceError(f"Couldn't read the uploaded file from S3 ({code}).") from err
        except BotoCoreError as err:
            raise SourceError(f"Couldn't reach S3: {err}") from err

    return read


def make_local_reader(directory: str) -> SourceReader:
    base = Path(directory).resolve()

    def read(key: str) -> bytes:
        path = (base / key).resolve()
        if base not in path.parents:
            raise SourceError("Invalid upload key.")
        if not path.is_file():
            raise SourceError("The uploaded file was not found. Upload it again.")
        with path.open("rb") as f:
            return _check_size(f.read(MAX_SOURCE_BYTES + 1))

    return read


def make_source_reader(settings: Settings) -> SourceReader:
    if settings.s3_bucket:
        return make_s3_reader(settings.s3_bucket, settings.aws_region)
    return make_local_reader(settings.upload_dir)
