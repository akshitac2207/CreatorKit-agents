"""Reel analysis and the Reach Score (step 7).

Gemini watches the uploaded video and scores the three signals Instagram has publicly said
it ranks reels on: watch time, sends per reach and likes per reach. Each score carries the
reason behind it and one fix. The Reach Score is their weighted average, computed here so it
is the same for the same scores; it promises a better-informed post, not views.
"""

import io
import logging
import time
from collections.abc import Callable

from app.resilience import call_with_retries
from app.schemas import REACH_SIGNALS, AnalyzeInput, ReelAnalysis, SignalScore
from app.voice import voice_brief

log = logging.getLogger(__name__)

# Progress keys, in run order: getting the video to the model, then scoring it.
REEL_STEPS = ("watcher", "scorer")
# Watch time matters most for reach to non-followers, then sends, then likes.
REACH_WEIGHTS = {"watch_time": 0.5, "sends_per_reach": 0.3, "likes_per_reach": 0.2}
SIGNAL_LABELS = {
    "watch_time": "Watch time",
    "sends_per_reach": "Sends per reach",
    "likes_per_reach": "Likes per reach",
}
DISCLAIMER = "A guide to a better-informed post, not a promise of views."
# Gemini takes videos up to about 20 MB inline; larger ones go through the Files API.
INLINE_LIMIT_BYTES = 18 * 1024 * 1024
FILE_READY_TIMEOUT_SECONDS = 180
# Without a limit a request Gemini never answers would hold a worker thread forever.
REQUEST_TIMEOUT_SECONDS = 75
# With a fallback model set, a busy main model gets one quick retry before switching to it.
RETRY_DELAYS_WITH_FALLBACK = (2.0,)
TIMEOUT_MESSAGE = "Gemini took too long to watch this video. Please try again in a few minutes."

StepReporter = Callable[[str], None]
ReelRunner = Callable[[AnalyzeInput, bytes, StepReporter], ReelAnalysis]


class ReelTimeout(Exception):
    """Gemini never answered; the message is shown to the user."""


def _timed_out(err: Exception) -> bool:
    # httpx raises ReadTimeout and friends; Gemini itself answers 504 DEADLINE_EXCEEDED.
    return "Timeout" in type(err).__name__ or getattr(err, "code", None) == 504


def _once_more_on_timeout[T](call: Callable[[], T], again: Callable[[], T]) -> T:
    """Run call(), then again() if Gemini doesn't answer in time."""
    try:
        return call()
    except Exception as err:
        if not _timed_out(err):
            raise
        log.warning("Gemini did not answer in time (%s); trying once more", type(err).__name__)
    try:
        return again()
    except Exception as err:
        if _timed_out(err):
            raise ReelTimeout(TIMEOUT_MESSAGE) from err
        raise


def reach_score(signals: list[SignalScore]) -> int:
    by_signal = {s.signal: s.score for s in signals}
    return round(sum(by_signal[name] * weight for name, weight in REACH_WEIGHTS.items()))


def analysis_result(analysis: ReelAnalysis, job_input: AnalyzeInput) -> dict:
    """jobs.result for an analyze job."""
    return {
        "videoId": job_input.videoId,
        "reachScore": reach_score(analysis.signals),
        "summary": analysis.summary,
        "hook": analysis.hook,
        "signals": [
            {
                "signal": s.signal,
                "label": SIGNAL_LABELS[s.signal],
                "weight": REACH_WEIGHTS[s.signal],
                "score": s.score,
                "reason": s.reason,
                "fix": s.fix,
            }
            for s in analysis.signals
        ],
        "disclaimer": DISCLAIMER,
    }


def reel_prompt(job_input: AnalyzeInput) -> str:
    duration = job_input.video.durationSeconds
    length = f"{duration:.0f} seconds" if duration else "unknown length"
    caption = job_input.caption.strip() or "(no caption written yet)"
    return (
        "You are a reach analyst for Instagram Reels. Watch the attached reel "
        f"({length}) and score it on the three signals Instagram has publicly said it ranks "
        "on, each 0-100 where 50 is an average reel in this niche:\n"
        "- watch_time: will viewers stay to the end and rewatch? Judge the hook in the first "
        "3 seconds, pacing, dead air, and whether the ending loops or pays off.\n"
        "- sends_per_reach: will viewers send it to a friend by DM? Judge relatability, "
        "usefulness and 'this is so you' moments.\n"
        "- likes_per_reach: will viewers like it? Judge craft, emotion and clarity.\n\n"
        f"Creator niche: {job_input.niche or 'not set'}. Goal: {job_input.goal or 'grow reach'}.\n"
        f"Planned caption: {caption}\n"
        f"{voice_brief(job_input.voice, style=False)}\n\n"
        "Every reason must point at what is actually in this video, naming moments with "
        "timestamps like 0:03. Every fix must be one concrete edit the creator can make. "
        "Be honest: do not inflate scores and never promise views. Return exactly one entry "
        f"per signal ({', '.join(REACH_SIGNALS)})."
    )


def _model_name(model: str) -> str:
    # LLM_MODEL is in LiteLLM form for CrewAI ("gemini/..."); the genai client wants it bare.
    return model.split("/", 1)[1] if model.startswith("gemini/") else model


def make_reel_runner(
    model: str,
    api_key: str,
    fallback_model: str | None = None,
    client=None,
    sleep: Callable[[float], None] = time.sleep,
) -> ReelRunner:
    from google import genai
    from google.genai import types

    client = client or genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000),
    )

    def _video_part(video: bytes, mime_type: str):
        if len(video) <= INLINE_LIMIT_BYTES:
            return types.Part.from_bytes(data=video, mime_type=mime_type), None
        uploaded = client.files.upload(
            file=io.BytesIO(video), config=types.UploadFileConfig(mime_type=mime_type)
        )
        waited = 0.0
        while getattr(uploaded.state, "name", str(uploaded.state)) == "PROCESSING":
            if waited >= FILE_READY_TIMEOUT_SECONDS:
                raise TimeoutError("Gemini took too long to process the video.")
            sleep(3)
            waited += 3
            uploaded = client.files.get(name=uploaded.name)
        if getattr(uploaded.state, "name", str(uploaded.state)) != "ACTIVE":
            raise ValueError("Gemini could not process this video.")
        return uploaded, uploaded.name

    def run(job_input: AnalyzeInput, video: bytes, on_step: StepReporter) -> ReelAnalysis:
        on_step(REEL_STEPS[0])
        part, file_name = _video_part(video, job_input.video.contentType or "video/mp4")
        try:
            on_step(REEL_STEPS[1])
            config = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ReelAnalysis,
                temperature=0.4,
            )
            prompt = reel_prompt(job_input)

            def call(name: str):
                return client.models.generate_content(
                    model=_model_name(name), contents=[part, prompt], config=config
                )

            def busy_retries():
                if not fallback_model:
                    return call_with_retries(lambda: call(model), sleep=sleep)
                return call_with_retries(
                    lambda: call(model),
                    lambda: call(fallback_model),
                    delays=RETRY_DELAYS_WITH_FALLBACK,
                    sleep=sleep,
                )

            # After a timeout go straight to the fallback model, or the same one without it.
            response = _once_more_on_timeout(busy_retries, lambda: call(fallback_model or model))
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, ReelAnalysis):
                return ReelAnalysis.model_validate(parsed.model_dump())
            return ReelAnalysis.model_validate_json(response.text)
        finally:
            if file_name:
                try:
                    client.files.delete(name=file_name)
                except Exception:  # noqa: BLE001 - Gemini deletes files after 48 hours anyway
                    log.warning("Could not delete Gemini file %s", file_name)

    return run


def fake_reel(job_input: AnalyzeInput) -> ReelAnalysis:
    """Sample-mode analysis from the length and caption only: no model watches the video."""
    duration = job_input.video.durationSeconds or 30
    caption = job_input.caption.strip().lower()
    if duration <= 15:
        watch = (78, f"At {duration:.0f}s it is short enough that most viewers reach the end.")
    elif duration <= 45:
        watch = (64, f"At {duration:.0f}s viewers need a reason to stay past the first 3 seconds.")
    else:
        watch = (50, f"At {duration:.0f}s many viewers will drop off before the payoff.")
    shareable = any(w in caption for w in ("send", "share", "tag", "friend"))
    sends = (
        (70, "The caption asks viewers to send it to someone.")
        if shareable
        else (46, "Nothing invites viewers to send this to a friend.")
    )
    if not caption:
        likes = (45, "There is no caption yet, so there is no prompt to engage.")
    elif "?" in caption:
        likes = (66, "The caption asks a question, which invites a reaction.")
    else:
        likes = (55, "The caption describes the reel but asks nothing of the viewer.")
    return ReelAnalysis(
        summary=(
            "Sample analysis (USE_FAKE_CREW is on): scored from the video's length and the "
            "caption only; no model watched the video."
        ),
        hook="Not checked in sample mode.",
        signals=[
            SignalScore(
                signal="watch_time",
                score=watch[0],
                reason=watch[1],
                fix="Open on the most surprising moment and cut any pause longer than a second.",
            ),
            SignalScore(
                signal="sends_per_reach",
                score=sends[0],
                reason=sends[1],
                fix="End with a line like 'send this to the friend who needs it'.",
            ),
            SignalScore(
                signal="likes_per_reach",
                score=likes[0],
                reason=likes[1],
                fix="Add a caption that asks one simple question about the reel.",
            ),
        ],
    )


def make_fake_reel_runner(delay_seconds: float) -> ReelRunner:
    def run(job_input: AnalyzeInput, _video: bytes, on_step: StepReporter) -> ReelAnalysis:
        for step in REEL_STEPS:
            on_step(step)
            if delay_seconds > 0:
                time.sleep(delay_seconds / len(REEL_STEPS))
        return fake_reel(job_input)

    return run
