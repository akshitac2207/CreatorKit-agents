import threading
import time
from datetime import timedelta

from app.fake_crew import fake_week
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


def test_worker_runs_at_most_agent_concurrency_jobs_at_once(db, make_job):
    for i in range(6):
        make_job(age=timedelta(minutes=i))
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}

    def slow(plan_input, on_step):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.1)
        with lock:
            state["now"] -= 1
        return fake_week(plan_input)

    worker = Worker(
        db, Runners(plan=slow), poll_interval=0.02, stale_after=timedelta(minutes=15), concurrency=2
    )
    worker.start()
    try:
        assert wait_for(lambda: db.jobs.count_documents({"status": "done"}) == 6, timeout=10)
    finally:
        worker.stop()

    assert state["peak"] == 2  # two ran side by side, never three
    assert db.jobs.count_documents({"status": "done"}) == 6


def test_concurrent_workers_never_run_a_job_twice(db, make_job):
    for i in range(8):
        make_job(age=timedelta(minutes=i))
    seen = []

    def record(plan_input, on_step):
        seen.append(plan_input.niche)
        time.sleep(0.02)
        return fake_week(plan_input)

    worker = Worker(
        db,
        Runners(plan=record),
        poll_interval=0.01,
        stale_after=timedelta(minutes=15),
        concurrency=4,
    )
    worker.start()
    try:
        assert wait_for(lambda: db.jobs.count_documents({"status": "done"}) == 8, timeout=10)
    finally:
        worker.stop()

    assert len(seen) == 8
    assert db.posts.count_documents({}) == 8 * 7
