"""A tiny in-memory stand-in for the redis-py calls the worker makes (LPUSH, BRPOP, close)."""

import threading
import time

import redis


class FakeRedis:
    def __init__(self):
        self.lists: dict[str, list[str]] = {}
        self.down = False  # while True every call raises, like an unreachable server
        self.calls = 0
        self.closed = False
        self._lock = threading.Lock()

    def lpush(self, key, value):
        self._check()
        with self._lock:
            self.lists.setdefault(key, []).insert(0, str(value))

    def brpop(self, keys, timeout=0):
        deadline = time.monotonic() + timeout
        while True:
            self._check()
            with self._lock:
                for key in keys:  # like Redis, the first non-empty list in key order wins
                    if self.lists.get(key):
                        return key, self.lists[key].pop()
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.005)

    def close(self):
        self.closed = True

    def _check(self):
        self.calls += 1
        if self.down:
            raise redis.exceptions.ConnectionError("Error 111 connecting to localhost:6379")
