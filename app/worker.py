import logging
import threading
import time
from datetime import timedelta

from pymongo.database import Database

from app.jobs import Runners, process_job_by_id, process_next_job
from app.redis_queue import QueueUnavailable, RedisQueue

log = logging.getLogger(__name__)


class Worker:
    """Background threads that keep processing jobs; crews are blocking calls.

    `concurrency` threads run side by side, so that many jobs can run at once. They never
    take the same job: each claims it with one atomic update in MongoDB.

    With a RedisQueue, threads wait on the jobs:<type> lists and run the job a message names.
    Whenever Redis has nothing (or is down) they poll MongoDB instead, so queued jobs are never
    stuck behind a missing message and a Redis outage only costs the push latency. After an
    outage the worker tries Redis again every `redis_retry_seconds`.
    """

    def __init__(
        self,
        db: Database,
        runners: Runners,
        poll_interval: float,
        stale_after: timedelta,
        concurrency: int = 1,
        queue: RedisQueue | None = None,
        redis_retry_seconds: float = 5.0,
    ):
        self.db = db
        self.runners = runners
        self.poll_interval = poll_interval
        self.stale_after = stale_after
        self.concurrency = max(1, concurrency)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.queue = queue
        self.redis_retry_seconds = redis_retry_seconds
        self._redis_lock = threading.Lock()
        self._redis_up: bool | None = None  # None until the first attempt
        self._redis_retry_at = 0.0

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    @property
    def redis_status(self) -> str:
        """ "disabled" without a queue, otherwise "up" or "down" as last seen."""
        if self.queue is None:
            return "disabled"
        return "down" if self._redis_up is False else "up"

    def start(self) -> None:
        self._threads = [
            threading.Thread(target=self._loop, name=f"job-worker-{i}", daemon=True)
            for i in range(1, self.concurrency + 1)
        ]
        for thread in self._threads:
            thread.start()

    def stop(self, timeout: float = 5) -> None:
        # A crew already running finishes in the background; its job is reclaimed if cut off.
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout)
        if self.queue:
            self.queue.close()

    def _redis_due(self) -> bool:
        return self.queue is not None and time.monotonic() >= self._redis_retry_at

    def _note_redis(self, error: QueueUnavailable | None) -> None:
        with self._redis_lock:
            if error is None:
                if self._redis_up is False:
                    log.info("Redis is back; picking up jobs from it again")
                self._redis_up = True
                return
            if self._redis_up is not False:
                log.warning("Redis unavailable (%s); polling MongoDB until it is back", error)
            self._redis_up = False
            self._redis_retry_at = time.monotonic() + self.redis_retry_seconds

    def _iterate(self) -> None:
        """One step: run the job a Redis message names, else poll MongoDB for one."""
        blocked = False
        if self._redis_due():
            try:
                job_id = self.queue.pop(self.runners.types, max(self.poll_interval, 0.1))
            except QueueUnavailable as err:
                self._note_redis(err)
            else:
                self._note_redis(None)
                if job_id is not None:
                    process_job_by_id(self.db, job_id, self.runners)
                    return
                blocked = True  # the wait for a message was this iteration's idle time
        # Polling is the fallback without Redis, and the safety net with it: it picks up jobs
        # whose message was lost (Redis was down when the API pushed) and stale running ones.
        status = process_next_job(self.db, self.runners, self.stale_after)
        if status is None and not blocked:
            self._stop.wait(self.poll_interval)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._iterate()
            except Exception:  # noqa: BLE001 - e.g. a dropped DB connection; retry later
                log.exception("Worker iteration failed")
                self._stop.wait(self.poll_interval)
