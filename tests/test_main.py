import mongomock
from fastapi.testclient import TestClient

import app.main as main


def test_health_reports_db_and_worker(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "mongodb://example/creatorkit")
    monkeypatch.setenv("WORKER_ENABLED", "false")
    monkeypatch.setenv("USE_FAKE_CREW", "false")
    monkeypatch.setenv("LLM_MODEL", "gemini/gemini-3.8-flash")
    monkeypatch.delenv("S3_BUCKET", raising=False)  # ignore the developer's .env
    client = mongomock.MongoClient()
    monkeypatch.setattr(main, "connect", lambda uri: (client, client.creatorkit))

    with TestClient(main.app) as http:
        body = http.get("/health").json()

    assert body == {
        "status": "ok",
        "storage": "local",
        "db": "up",
        "worker": "stopped",
        "redis": "disabled",
        "model": "gemini/gemini-3.8-flash",
    }


def test_worker_needs_a_gemini_key(monkeypatch):
    import pytest

    monkeypatch.setenv("MONGODB_URI", "mongodb://example/creatorkit")
    monkeypatch.setenv("WORKER_ENABLED", "true")
    monkeypatch.setenv("USE_FAKE_CREW", "false")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    client = mongomock.MongoClient()
    monkeypatch.setattr(main, "connect", lambda uri: (client, client.creatorkit))

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        with TestClient(main.app):
            pass


def test_fake_crew_needs_no_key_and_processes_jobs(monkeypatch, db, make_job):
    import time

    monkeypatch.setenv("MONGODB_URI", "mongodb://example/creatorkit")
    monkeypatch.setenv("WORKER_ENABLED", "true")
    monkeypatch.setenv("USE_FAKE_CREW", "true")
    monkeypatch.setenv("FAKE_CREW_DELAY_SECONDS", "0")
    monkeypatch.setenv("POLL_INTERVAL_SECONDS", "0.05")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr(main, "connect", lambda uri: (db.client, db))
    job = make_job()

    with TestClient(main.app) as http:
        assert http.get("/health").json()["model"] == "fake-crew"
        deadline = time.monotonic() + 5
        while db.jobs.find_one({"_id": job["_id"]})["status"] != "done":
            assert time.monotonic() < deadline, "job was not processed"
            time.sleep(0.05)

    posts = list(db.posts.find({"jobId": job["_id"]}))
    assert len(posts) == 7
    assert "Home fitness" in posts[0]["idea"]
