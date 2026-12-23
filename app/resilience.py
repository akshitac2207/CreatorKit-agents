"""Retrying Gemini when it is overloaded, then trying a fallback model once.

Gemini answers 429 (quota or rate limit) and 503 (overloaded) when it is busy, and a retry a
few seconds later usually works. Each LLM call is retried up to 3 times with a growing delay;
if the model is still failing, the same call runs once on the fallback model, if one is set.
Any other error is raised straight away.
"""

import logging
import re
import time
from collections.abc import Callable

log = logging.getLogger(__name__)

# Seconds to wait before retry 1, 2 and 3.
RETRY_DELAYS = (2.0, 5.0, 12.0)
RETRYABLE_CODES = {429, 503}
_RETRYABLE_TEXT = re.compile(r"\b(429|503)\b|RESOURCE_EXHAUSTED|\bUNAVAILABLE\b")

BUSY_MESSAGE = (
    "The AI model is busy or over its quota right now (Gemini returned 429 or 503) and "
    "still failed after retrying. Please try again in a few minutes."
)


class FallbackUnavailable(Exception):
    """The fallback can't take this call; the main model's own error is raised instead."""


def _chain(err: BaseException):
    seen = set()
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        yield err
        err = err.__cause__ or err.__context__


def is_overloaded(err: BaseException) -> bool:
    """True for a Gemini 429 or 503, also when CrewAI wrapped the original error."""
    for e in _chain(err):
        for attr in ("code", "status_code", "http_status"):
            if getattr(e, attr, None) in RETRYABLE_CODES:
                return True
        if _RETRYABLE_TEXT.search(str(e)):
            return True
    return False


def timed_out(err: BaseException) -> bool:
    """True when the model never answered (httpx timeouts, or Gemini's own 504)."""
    return any(
        "Timeout" in type(e).__name__ or getattr(e, "code", None) == 504 for e in _chain(err)
    )


def call_with_retries[T](
    call: Callable[[], T],
    fallback: Callable[[], T] | None = None,
    delays: tuple[float, ...] = RETRY_DELAYS,
    sleep: Callable[[float], None] = time.sleep,
    switch_on_timeout: bool = False,
) -> T:
    """Run call(); on a 429/503 retry after each delay, then run fallback() once.

    With switch_on_timeout, a call that is never answered goes straight to the fallback:
    waiting out the same model again would take minutes.
    """
    last_error: Exception | None = None
    for attempt in range(len(delays) + 1):
        try:
            return call()
        except Exception as err:
            if switch_on_timeout and fallback is not None and timed_out(err):
                last_error = err
                break
            if not is_overloaded(err):
                raise
            last_error = err
            if attempt < len(delays):
                log.warning(
                    "Model busy (%s); retry %d of %d in %gs",
                    type(err).__name__,
                    attempt + 1,
                    len(delays),
                    delays[attempt],
                )
                sleep(delays[attempt])
    if fallback is None:
        raise last_error
    log.warning("Model still failing (%s); trying the fallback model", type(last_error).__name__)
    try:
        return fallback()
    except FallbackUnavailable as err:
        log.warning("The fallback could not help: %s", err)
        raise last_error from err


def make_resilient(llm, fallback=None, delays=RETRY_DELAYS, sleep=time.sleep):
    """Make llm.call retry on 429/503 and then use `fallback.call`. Returns the same llm."""
    main_call = llm.call

    def call(*args, **kwargs):
        return call_with_retries(
            lambda: main_call(*args, **kwargs),
            (lambda: fallback.call(*args, **kwargs)) if fallback is not None else None,
            delays,
            sleep,
            switch_on_timeout=True,
        )

    # LLM objects are pydantic models, which refuse new attributes: set it on the instance.
    object.__setattr__(llm, "call", call)
    return llm
