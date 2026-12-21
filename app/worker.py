import logging
import threading
from datetime import timedelta

from pymongo.database import Database

from app.jobs import Runners, process_next_job

log = logging.getLogger(__name__)


class Worker:
    """Background threads that keep processing jobs; crews are blocking calls.

    `concurrency` threads run side by side, so that many jobs can run at once. They never
    take the same job: each claims it with one atomic update in MongoDB.
    """

    def __init__(
        self,
        db: Database,
        runners: Runners,
        poll_interval: float,
        stale_after: timedelta,
        concurrency: int = 1,
    ):
        self.db = db
        self.runners = runners
        self.poll_interval = poll_interval
        self.stale_after = stale_after
        self.concurrency = max(1, concurrency)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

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

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                status = process_next_job(self.db, self.runners, self.stale_after)
            except Exception:  # noqa: BLE001 - e.g. a dropped DB connection; retry later
                log.exception("Worker iteration failed")
                status = None
            if status is None:
                self._stop.wait(self.poll_interval)
