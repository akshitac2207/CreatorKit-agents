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


def _check_size(data: bytes, max_bytes: int = MAX_SOURCE_BYTES) -> bytes:
    if len(data) > max_bytes:
        raise SourceError(f"The uploaded file is larger than {max_bytes // (1024 * 1024)} MB.")
    return data


def make_s3_reader(
    bucket: str, region: str, client=None, max_bytes: int = MAX_SOURCE_BYTES
) -> SourceReader:
    # Credentials come from boto3's default chain (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY).
    s3 = client or boto3.client("s3", region_name=region)

    def read(key: str) -> bytes:
        try:
            body = s3.get_object(Bucket=bucket, Key=key)["Body"]
            return _check_size(body.read(max_bytes + 1), max_bytes)
        except ClientError as err:
            code = err.response.get("Error", {}).get("Code", "")
            if code in {"NoSuchKey", "404", "NotFound"}:
                raise SourceError("The uploaded file was not found. Upload it again.") from err
            raise SourceError(f"Couldn't read the uploaded file from S3 ({code}).") from err
        except BotoCoreError as err:
            raise SourceError(f"Couldn't reach S3: {err}") from err

    return read


def make_local_reader(directory: str, max_bytes: int = MAX_SOURCE_BYTES) -> SourceReader:
    base = Path(directory).resolve()

    def read(key: str) -> bytes:
        path = (base / key).resolve()
        if base not in path.parents:
            raise SourceError("Invalid upload key.")
        if not path.is_file():
            raise SourceError("The uploaded file was not found. Upload it again.")
        with path.open("rb") as f:
            return _check_size(f.read(max_bytes + 1), max_bytes)

    return read


def make_source_reader(settings: Settings) -> SourceReader:
    if settings.s3_bucket:
        return make_s3_reader(settings.s3_bucket, settings.aws_region)
    return make_local_reader(settings.upload_dir)


def make_video_reader(settings: Settings) -> SourceReader:
    """Reads uploaded videos for analyze jobs, up to MAX_VIDEO_MB (same limit as api/)."""
    max_bytes = settings.max_video_mb * 1024 * 1024
    if settings.s3_bucket:
        return make_s3_reader(settings.s3_bucket, settings.aws_region, max_bytes=max_bytes)
    return make_local_reader(settings.upload_dir, max_bytes=max_bytes)
