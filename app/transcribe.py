"""Transcribe jobs: one audio clip in, its text out, using Gemini's audio input.

The clip is sent as bytes with a fixed instruction, so the model writes what is said and
nothing else. It uses the same retry and fallback model as the crews (app/resilience.py).
"""

import re
import time
from collections.abc import Callable

from app.crew import TRANSCRIBE_STEPS, StepReporter, TranscribeRunner, _ignore_step
from app.resilience import call_with_retries
from app.schemas import TranscribeInput

# uploads/<userId>/voice/<id>.<ext>, the shape POST /voice/transcribe in api/ stores.
VOICE_KEY = re.compile(r"^uploads/([0-9a-f]{24})/voice/[0-9a-f]{24}\.(webm|mp4|ogg|wav)$")
AUDIO_TYPES = {"webm": "audio/webm", "mp4": "audio/mp4", "ogg": "audio/ogg", "wav": "audio/wav"}

BASE_INSTRUCTION = (
    "Transcribe exactly what is said in this audio. Add no words, no summary and no "
    "commentary. Reply with the transcript only. If no speech is audible, or you cannot "
    "understand it, return an empty string. Never invent or complete sentences."
)
STYLE_INSTRUCTIONS = {
    "roman": (
        "Write Hindi and Telugu in Roman letters, the way Indian creators type them on "
        "Instagram, and keep English words as spoken."
    ),
    "native": "Write each language in its native script.",
    "english": "Translate nothing and write English only.",
}


def transcribe_instruction(style: str) -> str:
    return f"{BASE_INSTRUCTION} {STYLE_INSTRUCTIONS[style]}"


def own_voice_key(key: str, user_id: object) -> bool:
    """True only for a voice clip under this job's own user, whatever the job input says."""
    match = VOICE_KEY.match(key)
    return bool(match) and match.group(1) == str(user_id)


def audio_mime(key: str) -> str:
    return AUDIO_TYPES[key.rsplit(".", 1)[1]]


def _model_name(model: str) -> str:
    return model.removeprefix("gemini/")  # LLM_MODEL uses CrewAI's "gemini/<name>" form


def make_transcribe_runner(
    model: str,
    api_key: str,
    fallback_model: str | None = None,
    client=None,
    sleep: Callable[[float], None] = time.sleep,
) -> TranscribeRunner:
    from google import genai
    from google.genai import types

    client = client or genai.Client(api_key=api_key)

    def run(
        job_input: TranscribeInput, audio: bytes, mime: str, on_step: StepReporter = _ignore_step
    ) -> str:
        on_step(TRANSCRIBE_STEPS[0])
        config = types.GenerateContentConfig(
            system_instruction=transcribe_instruction(job_input.style),
            temperature=0.0,  # a transcript should not vary between runs
        )
        contents = [types.Part.from_bytes(data=audio, mime_type=mime), "Transcribe this audio."]

        def generate(name: str) -> str:
            response = client.models.generate_content(
                model=_model_name(name), contents=contents, config=config
            )
            return response.text or ""

        fallback = None
        if fallback_model and fallback_model != model:
            fallback = lambda: generate(fallback_model)  # noqa: E731
        return call_with_retries(lambda: generate(model), fallback, sleep=sleep)

    return run
