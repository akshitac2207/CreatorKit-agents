from datetime import timedelta

import pytest
from google.genai import errors

from app.crew import build_llm
from app.jobs import Runners, process_next_job
from app.resilience import (
    BUSY_MESSAGE,
    RETRY_DELAYS,
    call_with_retries,
    is_overloaded,
    make_resilient,
)


def overloaded(code=503):
    return errors.ServerError(code, {"error": {"message": "The model is overloaded"}})


class FlakyCall:
    """Raises the given errors in order, then returns "ok"."""

    def __init__(self, *failures):
        self.failures = list(failures)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return "ok"


def test_is_overloaded_recognises_429_and_503_even_when_wrapped():
    assert is_overloaded(overloaded(503))
    assert is_overloaded(overloaded(429))
    assert not is_overloaded(errors.ClientError(400, {"error": {"message": "bad request"}}))
    assert not is_overloaded(ValueError("nothing to see"))
    try:
        try:
            raise overloaded()
        except Exception as inner:
            raise RuntimeError("LLM call failed") from inner
    except RuntimeError as wrapped:
        assert is_overloaded(wrapped)


def test_a_503_is_retried_with_growing_delays_until_it_works():
    call, waits = FlakyCall(overloaded(), overloaded()), []

    assert call_with_retries(call, sleep=waits.append) == "ok"

    assert call.calls == 3
    assert waits == [RETRY_DELAYS[0], RETRY_DELAYS[1]]
    assert RETRY_DELAYS == tuple(sorted(RETRY_DELAYS)) and len(set(RETRY_DELAYS)) == 3


def test_gives_up_after_three_retries_without_a_fallback():
    call, waits = FlakyCall(*[overloaded(429)] * 10), []

    with pytest.raises(errors.ServerError):
        call_with_retries(call, sleep=waits.append)

    assert call.calls == 4  # the first try and 3 retries
    assert waits == list(RETRY_DELAYS)


def test_runs_the_fallback_once_after_the_retries_fail():
    call, fallback, waits = FlakyCall(*[overloaded()] * 10), FlakyCall(), []

    assert call_with_retries(call, fallback, sleep=waits.append) == "ok"

    assert (call.calls, fallback.calls) == (4, 1)


def test_other_errors_are_raised_at_once_without_retry_or_fallback():
    call, fallback, waits = FlakyCall(ValueError("bad prompt")), FlakyCall(), []

    with pytest.raises(ValueError):
        call_with_retries(call, fallback, sleep=waits.append)

    assert (call.calls, fallback.calls, waits) == (1, 0, [])


def test_make_resilient_wraps_the_llm_call_with_retries_and_the_fallback():
    waits = []

    class FakeLLM:
        def __init__(self, failures):
            self.flaky = FlakyCall(*failures)

        def call(self, *args, **kwargs):
            return self.flaky()

    main, backup = FakeLLM([overloaded()] * 10), FakeLLM([])

    llm = make_resilient(main, backup, sleep=waits.append)

    assert llm.call("hello") == "ok"
    assert (main.flaky.calls, backup.flaky.calls) == (4, 1)
    assert waits == list(RETRY_DELAYS)


def test_build_llm_keeps_the_gemini_class_after_wrapping():
    llm = build_llm(
        "gemini/gemini-3.8-flash", "test-key", 1000, fallback_model="gemini/gemini-3.1-flash-lite"
    )

    assert type(llm).__name__ == "GeminiCompletion"
    assert llm.model == "gemini-3.8-flash"


def test_a_job_fails_with_a_readable_error_when_the_model_stays_busy(db, make_job):
    def always_busy(plan_input, on_step):
        raise overloaded()

    make_job()

    status = process_next_job(db, Runners(plan=always_busy), timedelta(minutes=15))

    job = db.jobs.find_one()
    assert status == "failed"
    assert job["result"] == {"error": BUSY_MESSAGE}
