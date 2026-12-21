import time
from datetime import timedelta

import pytest

from app.jobs import Runners
from app.redis_queue import QueueUnavailable, RedisQueue, queue_key
from app.worker import Worker
from tests.fake_redis import FakeRedis


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def make_worker(db, runners, fake, **kwargs):
    return Worker(
        db,
        runners,
        poll_interval=0.05,
        stale_after=timedelta(minutes=15),
        queue=RedisQueue("redis://unused", client=fake),
        redis_retry_seconds=0.1,
        **kwargs,
    )


def done(db):
    return db.jobs.count_documents({"status": "done"})


def test_pop_takes_the_oldest_id_from_the_job_type_lists():
    fake = FakeRedis()
    queue = RedisQueue("redis://unused", client=fake)
    fake.lpush(queue_key("plan"), "first")
    fake.lpush(queue_key("plan"), "second")
    fake.lpush(queue_key("review"), "other")

    assert queue.pop(["plan", "repurpose"], timeout=0.05) == "first"
    assert queue.pop(["plan", "repurpose"], timeout=0.05) == "second"
    assert queue.pop(["plan", "repurpose"], timeout=0.05) is None
    assert fake.lists[queue_key("review")] == ["other"]  # not a type this worker listens to


def test_pop_raises_when_redis_is_down():
    fake = FakeRedis()
    fake.down = True

    with pytest.raises(QueueUnavailable):
        RedisQueue("redis://unused", client=fake).pop(["plan"], timeout=0.05)


def test_worker_runs_jobs_named_by_redis_messages(db, make_job, fake_runner):
    fake = FakeRedis()
    job = make_job()
    fake.lpush(queue_key("plan"), job["_id"])
    worker = make_worker(db, Runners(plan=fake_runner), fake)

    worker.start()
    try:
        assert wait_for(lambda: done(db) == 1)
    finally:
        worker.stop()

    assert fake_runner.calls and worker.redis_status == "up"
    assert fake.closed


def test_a_message_for_a_job_that_is_not_queued_is_skipped(db, make_job, fake_runner):
    fake = FakeRedis()
    finished = make_job(status="done")
    taken = make_job(status="running")
    for job in (finished, taken):
        fake.lpush(queue_key("plan"), job["_id"])
        fake.lpush(queue_key("plan"), job["_id"])  # duplicate message too
    fake.lpush(queue_key("plan"), "garbage")
    worker = make_worker(db, Runners(plan=fake_runner), fake)

    worker.start()
    try:
        assert wait_for(lambda: not any(fake.lists.values()))
        time.sleep(0.2)
    finally:
        worker.stop()

    assert fake_runner.calls == []
    assert db.jobs.find_one({"_id": finished["_id"]})["status"] == "done"


def test_a_job_is_not_run_twice_when_its_message_and_the_poll_both_see_it(
    db, make_job, fake_runner
):
    fake = FakeRedis()
    jobs = [make_job(age=timedelta(minutes=i)) for i in range(6)]
    for job in jobs:
        fake.lpush(queue_key("plan"), job["_id"])
        fake.lpush(queue_key("plan"), job["_id"])  # the API pushed twice
    worker = make_worker(db, Runners(plan=fake_runner), fake, concurrency=3)

    worker.start()
    try:
        assert wait_for(lambda: done(db) == 6)
        time.sleep(0.2)
    finally:
        worker.stop()

    assert len(fake_runner.calls) == 6


def test_polling_runs_jobs_when_redis_is_down_and_redis_resumes_after(db, make_job, fake_runner):
    fake = FakeRedis()
    fake.down = True
    polled = make_job()  # queued while Redis is unreachable: no message was ever pushed
    worker = make_worker(db, Runners(plan=fake_runner), fake)

    worker.start()
    try:
        assert wait_for(lambda: done(db) == 1)
        assert worker.redis_status == "down"
        assert worker.running  # the outage did not crash the worker

        fake.down = False
        pushed = make_job()
        fake.lpush(queue_key("plan"), pushed["_id"])
        assert wait_for(lambda: done(db) == 2)
        assert wait_for(lambda: worker.redis_status == "up")  # the next retry reconnects
    finally:
        worker.stop()

    assert db.jobs.find_one({"_id": polled["_id"]})["status"] == "done"
    assert db.jobs.find_one({"_id": pushed["_id"]})["status"] == "done"


def test_redis_dropping_mid_run_does_not_stop_the_worker(db, make_job, fake_runner):
    fake = FakeRedis()
    worker = make_worker(db, Runners(plan=fake_runner), fake)
    worker.start()
    try:
        assert wait_for(lambda: worker.redis_status == "up")
        fake.down = True
        make_job()
        assert wait_for(lambda: done(db) == 1)
        fake.down = False
        make_job()
        assert wait_for(lambda: done(db) == 2)
    finally:
        worker.stop()


def test_without_redis_the_worker_polls_as_before(db, make_job, fake_runner):
    make_job()
    worker = Worker(
        db, Runners(plan=fake_runner), poll_interval=0.05, stale_after=timedelta(minutes=15)
    )

    worker.start()
    try:
        assert wait_for(lambda: done(db) == 1)
    finally:
        worker.stop()

    assert worker.redis_status == "disabled"
