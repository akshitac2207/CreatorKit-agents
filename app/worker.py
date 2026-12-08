import logging
import threading
from datetime import timedelta

from pymongo.database import Database

from app.crew import PlanRunner
from app.jobs import process_next_job

log = logging.getLogger(__name__)


class Worker:
    """Background thread that keeps processing jobs; crews are blocking calls."""

    def __init__(
        self, db: Database, run_plan: PlanRunner, poll_interval: float, stale_after: timedelta
    ):
        self.db = db
        self.run_plan = run_plan
        self.poll_interval = poll_interval
        self.stale_after = stale_after
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="job-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5) -> None:
        # A crew already running finishes in the background; its job is reclaimed if cut off.
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                status = process_next_job(self.db, self.run_plan, self.stale_after)
            except Exception:  # noqa: BLE001 - e.g. a dropped DB connection; retry later
                log.exception("Worker iteration failed")
                status = None
            if status is None:
                self._stop.wait(self.poll_interval)
