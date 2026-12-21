"""Optional job pickup from Redis: the API pushes each new job's id onto jobs:<type>.

MongoDB stays the source of truth. A Redis message only says "look at this job now"; the
worker loads the job from MongoDB and claims it there, so a stale, duplicate or lost message
can never run a job twice or lose one.
"""

import logging

import redis

log = logging.getLogger(__name__)

CONNECT_TIMEOUT_SECONDS = 2


class QueueUnavailable(Exception):
    """Redis could not be reached; the worker polls MongoDB until it is back."""


def queue_key(job_type: str) -> str:
    return f"jobs:{job_type}"


class RedisQueue:
    def __init__(self, url: str, client=None):
        # from_url connects lazily, so an unreachable Redis fails on the first pop, not here.
        self.client = client or redis.Redis.from_url(
            url,
            decode_responses=True,
            socket_connect_timeout=CONNECT_TIMEOUT_SECONDS,
            socket_timeout=None,  # BRPOP blocks; its own timeout ends the wait
            health_check_interval=30,
        )

    def pop(self, job_types: list[str], timeout: float) -> str | None:
        """Block up to `timeout` seconds for the oldest job id on the given types' lists.

        The API LPUSHes, so BRPOP takes the oldest first. Raises QueueUnavailable when Redis
        is down or drops the connection.
        """
        if not job_types:
            return None
        try:
            item = self.client.brpop([queue_key(t) for t in job_types], timeout=timeout)
        except (redis.exceptions.RedisError, OSError) as err:
            raise QueueUnavailable(str(err) or type(err).__name__) from err
        return item[1] if item else None

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:  # noqa: BLE001 - closing is best effort
            pass
