import time
from datetime import timedelta

from app.jobs import Runners
from app.worker import Worker


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_worker_processes_queued_jobs_until_stopped(db, make_job, fake_runner):
    jobs = [make_job(age=timedelta(minutes=i)) for i in range(2)]
    worker = Worker(
        db, Runners(plan=fake_runner), poll_interval=0.05, stale_after=timedelta(minutes=15)
    )

    worker.start()
    try:
        assert worker.running
        done = lambda: db.jobs.count_documents({"status": "done"}) == 2  # noqa: E731
        assert wait_for(done)
    finally:
        worker.stop()

    assert not worker.running
    assert {j["_id"] for j in jobs} == {j["_id"] for j in db.jobs.find({"status": "done"})}


def test_worker_survives_a_failing_iteration(db, make_job, fake_runner, monkeypatch):
    import app.worker as worker_module

    real = worker_module.process_next_job
    calls = {"n": 0}

    def flaky(*args):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("lost connection")
        return real(*args)

    monkeypatch.setattr(worker_module, "process_next_job", flaky)
    make_job()
    worker = Worker(
        db, Runners(plan=fake_runner), poll_interval=0.05, stale_after=timedelta(minutes=15)
    )

    worker.start()
    try:
        assert wait_for(lambda: db.jobs.count_documents({"status": "done"}) == 1)
    finally:
        worker.stop()
