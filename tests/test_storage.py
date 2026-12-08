import io

import pytest
from botocore.exceptions import ClientError

from app.storage import (
    MAX_SOURCE_BYTES,
    SourceError,
    make_local_reader,
    make_s3_reader,
)


def test_local_reader_reads_inside_the_folder_only(tmp_path):
    (tmp_path / "uploads" / "u1").mkdir(parents=True)
    (tmp_path / "uploads" / "u1" / "a.txt").write_bytes(b"hello")
    (tmp_path / "secret.txt").write_bytes(b"no")
    read = make_local_reader(str(tmp_path / "uploads"))

    assert read("u1/a.txt") == b"hello"
    with pytest.raises(SourceError, match="not found"):
        read("u1/missing.txt")
    with pytest.raises(SourceError, match="Invalid"):
        read("../secret.txt")


def test_local_reader_rejects_files_over_the_limit(tmp_path):
    (tmp_path / "big.txt").write_bytes(b"x" * (MAX_SOURCE_BYTES + 1))
    with pytest.raises(SourceError, match="2 MB"):
        make_local_reader(str(tmp_path))("big.txt")


class FakeS3:
    def __init__(self, objects):
        self.objects = objects
        self.calls = []

    def get_object(self, Bucket, Key):  # noqa: N803 - boto3's argument names
        self.calls.append((Bucket, Key))
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": io.BytesIO(self.objects[Key])}


def test_s3_reader_gets_the_object_from_the_bucket():
    s3 = FakeS3({"uploads/u1/a.srt": b"subtitles"})
    read = make_s3_reader("creatorkit-uploads", "eu-west-1", client=s3)

    assert read("uploads/u1/a.srt") == b"subtitles"
    assert s3.calls == [("creatorkit-uploads", "uploads/u1/a.srt")]
    with pytest.raises(SourceError, match="not found"):
        read("uploads/u1/missing.srt")
