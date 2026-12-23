"""Groq as the last backup for the text agents, when Gemini is busy or doesn't answer.

Groq's API is OpenAI-compatible, so this uses the OpenAI client CrewAI already installs. It only
handles text: transcribe and analyze jobs stay on Gemini.

Groq counts the prompt plus the reply space a request reserves (max_completion_tokens) against
the tokens-per-minute limit, 8,000 on the free plan, and refuses a request that is over it. So
each request reserves only what is left after its prompt, and one that is too long for Groq is
not sent at all.
"""

import json
import logging
import time

from crewai.llms.providers.openai.completion import OpenAICompletion

from app.resilience import FallbackUnavailable, call_with_retries

log = logging.getLogger(__name__)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_TIMEOUT_SECONDS = 60
# The limit is per minute and a crew's steps follow each other. CrewAI retries a 429 twice by
# itself, but within seconds; this waits for the next minute and tries once more.
GROQ_RETRY_DELAYS = (60.0,)
# Less room than this would cut a week of posts off half way.
MIN_REPLY_TOKENS = 2500
SAFETY_TOKENS = 200
# Now and then the model writes JSON that breaks the schema and Groq answers 400; asking again
# usually works.
BAD_JSON_TRIES = 3


def estimate_tokens(value) -> int:
    """A cautious guess. UTF-8 bytes, because Hindi and Telugu use more tokens per letter."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return int(len(text.encode()) / 3.5) + 1


class GroqBackup:
    """Has the same call() as a CrewAI LLM; raises FallbackUnavailable when it can't help."""

    def __init__(
        self,
        model: str,
        api_key: str,
        max_tokens: int,
        tokens_per_minute: int,
        temperature: float | None = None,
        base_url: str = GROQ_BASE_URL,
        sleep=time.sleep,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.tokens_per_minute = tokens_per_minute
        self._options = {
            "model": model,
            "api_key": api_key,
            "base_url": base_url,
            "temperature": temperature,
            "timeout": GROQ_TIMEOUT_SECONDS,
            "max_retries": 0,
            "custom_openai": True,
            # gpt-oss models think before answering, and that uses up the reply space.
            "reasoning_effort": "low" if "gpt-oss" in model else None,
        }
        self._sleep = sleep

    def reply_tokens(self, messages, response_model=None) -> int:
        prompt = estimate_tokens(messages)
        if response_model is not None:
            prompt += estimate_tokens(response_model.model_json_schema())
        return min(self.max_tokens, self.tokens_per_minute - prompt - SAFETY_TOKENS)

    def call(self, messages, *args, **kwargs):
        room = self.reply_tokens(messages, kwargs.get("response_model"))
        if room < min(MIN_REPLY_TOKENS, self.max_tokens):
            raise FallbackUnavailable("the request is too long for Groq's per-minute limit")
        # One per call: jobs run side by side and each needs its own max_completion_tokens.
        llm = OpenAICompletion(**self._options, max_completion_tokens=room)
        log.info("Using the Groq backup (%s)", self.model)

        def ask():
            for tries_left in reversed(range(BAD_JSON_TRIES)):
                try:
                    return llm.call(messages, *args, **kwargs)
                except Exception as err:
                    if not tries_left or "json_validate_failed" not in str(err):
                        raise
                    log.warning("Groq returned invalid JSON; asking again")

        try:
            return call_with_retries(
                ask,
                delays=GROQ_RETRY_DELAYS,
                sleep=self._sleep,
            )
        except Exception as err:
            raise FallbackUnavailable(f"Groq failed: {type(err).__name__}") from err
