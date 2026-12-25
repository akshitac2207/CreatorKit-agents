"""Free hosted models for the text agents (plan, repurpose, review): Groq, then OpenRouter.

Both speak the OpenAI API, so this uses the OpenAI client CrewAI already installs. They go first
to save Gemini's small daily quota for what only Gemini does here: transcribe and analyze jobs.
Any failure moves the call on to the next model (see crew.build_llm).

Groq counts the prompt plus the reply space a request reserves (max_completion_tokens) against
the tokens-per-minute limit, 8,000 on the free plan, and refuses a request that is over it. So
each request reserves only what is left after its prompt, and one that is too long for Groq is
not sent at all.
"""

import json
import logging
import time

from crewai.llms.providers.openai.completion import OpenAICompletion
from pydantic import ValidationError

from app.resilience import FallbackUnavailable, call_with_retries

log = logging.getLogger(__name__)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GROQ_TIMEOUT_SECONDS = 60
OPENROUTER_TIMEOUT_SECONDS = 90
# When Groq is the last model left, wait for its per-minute limit to pass and try once more.
# (CrewAI retries a 429 twice by itself, but within seconds.)
NEXT_MINUTE = (60.0,)
# Less room than this would cut a week of posts off half way.
MIN_REPLY_TOKENS = 2500
SAFETY_TOKENS = 200
# Now and then a model writes JSON that breaks the schema; asking again usually works.
BAD_JSON_TRIES = 3


def estimate_tokens(value) -> int:
    """A cautious guess. UTF-8 bytes, because Hindi and Telugu use more tokens per letter."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return int(len(text.encode()) / 3.5) + 1


class HostedModel:
    """Has the same call() as a CrewAI LLM; raises FallbackUnavailable when it can't help."""

    def __init__(
        self,
        name: str,
        model: str,
        api_key: str,
        base_url: str,
        max_tokens: int,
        tokens_per_minute: int | None = None,
        retry_delays: tuple[float, ...] = (),
        sleep=time.sleep,
        **options,
    ):
        self.name = name
        self.model = model
        self.max_tokens = max_tokens
        self.tokens_per_minute = tokens_per_minute
        self._retry_delays = retry_delays
        self._sleep = sleep
        self._options = {
            "model": model,
            "api_key": api_key,
            "base_url": base_url,
            "max_retries": 0,
            "custom_openai": True,
            **options,
        }

    def reply_tokens(self, messages, response_model=None) -> int:
        if self.tokens_per_minute is None:
            return self.max_tokens
        prompt = estimate_tokens(messages)
        if response_model is not None:
            prompt += estimate_tokens(response_model.model_json_schema())
        return min(self.max_tokens, self.tokens_per_minute - prompt - SAFETY_TOKENS)

    def call(self, messages, *args, **kwargs):
        response_model = kwargs.get("response_model")
        room = self.reply_tokens(messages, response_model)
        if room < min(MIN_REPLY_TOKENS, self.max_tokens):
            raise FallbackUnavailable(f"the request is too long for {self.name}'s per-minute limit")
        # One per call: jobs run side by side and each needs its own max_completion_tokens.
        llm = OpenAICompletion(**self._options, max_completion_tokens=room)
        log.info("Using %s (%s)", self.name, self.model)

        def ask():
            for tries_left in reversed(range(BAD_JSON_TRIES)):
                try:
                    answer = llm.call(messages, *args, **kwargs)
                    if response_model is not None and isinstance(answer, str):
                        response_model.model_validate_json(answer)
                    return answer
                except Exception as err:
                    bad_json = isinstance(err, ValidationError) or "json_validate_failed" in str(
                        err
                    )
                    if not tries_left or not bad_json:
                        raise
                    log.warning("%s returned invalid JSON; asking again", self.name)

        try:
            return call_with_retries(ask, delays=self._retry_delays, sleep=self._sleep)
        except Exception as err:
            raise FallbackUnavailable(f"{self.name} failed: {type(err).__name__}") from err


def groq(
    model: str,
    api_key: str,
    max_tokens: int,
    tokens_per_minute: int,
    temperature: float | None = None,
    base_url: str = GROQ_BASE_URL,
    **options,
) -> HostedModel:
    return HostedModel(
        "Groq",
        model,
        api_key,
        base_url,
        max_tokens,
        tokens_per_minute,
        temperature=temperature,
        timeout=GROQ_TIMEOUT_SECONDS,
        # gpt-oss models think before answering, and that uses up the reply space.
        reasoning_effort="low" if "gpt-oss" in model else None,
        **options,
    )


def openrouter(
    models: tuple[str, ...],
    api_key: str,
    max_tokens: int,
    temperature: float | None = None,
    base_url: str = OPENROUTER_BASE_URL,
    **options,
) -> HostedModel:
    """OpenRouter tries `models` in order within one request."""
    return HostedModel(
        "OpenRouter",
        models[0],
        api_key,
        base_url,
        max_tokens,
        temperature=temperature,
        timeout=OPENROUTER_TIMEOUT_SECONDS,
        additional_params={
            "extra_body": {
                "models": list(models),
                # Only hosts that support everything the request asks for, such as the schema.
                "provider": {"require_parameters": True},
                "reasoning": {"effort": "low"},
            }
        },
        **options,
    )
