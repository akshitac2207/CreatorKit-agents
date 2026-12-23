"""Claiming queued jobs and writing results back, using the collections api/ defines."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from bson import ObjectId
from bson.errors import InvalidId
from pydantic import BaseModel, ValidationError
from pymongo import ReturnDocument
from pymongo.database import Database

from app.crew import (
    PLAN_STEPS,
    REPURPOSE_STEPS,
    REVIEW_STEPS,
    TRANSCRIBE_STEPS,
    PlanRunner,
    RepurposeRunner,
    ReviewRunner,
    TranscribeRunner,
)
from app.reel import REEL_STEPS, ReelRunner, ReelTimeout, analysis_result
from app.resilience import BUSY_MESSAGE, is_overloaded
from app.review import NEEDS_LOGS_MESSAGE, ReviewCheckFailed, check_review, has_logs, review_result
from app.schemas import (
    AnalyzeInput,
    BrandVoice,
    DraftSet,
    PlanInput,
    PostDraft,
    RepurposeInput,
    ReviewInput,
    TranscribeInput,
    WeekPlan,
)
from app.sources import MAX_SOURCE_CHARS, normalise, source_text
from app.storage import MAX_AUDIO_BYTES, SourceDeleter, SourceError, SourceReader
from app.transcribe import audio_mime, own_voice_key
from app.voice import voice_warnings

log = logging.getLogger(__name__)

# Job types this service runs.
SUPPORTED_TYPES = ["plan", "repurpose", "review", "transcribe", "analyze"]
# Plan jobs tell the Trend-scout which ideas the user posted recently, so it won't repeat them.
IDEAS_LOOKBACK_DAYS = 14
MAX_PREVIOUS_IDEAS = 60
STEPS = {
    "plan": PLAN_STEPS,
    "repurpose": REPURPOSE_STEPS,
    "review": REVIEW_STEPS,
    "analyze": REEL_STEPS,
    "transcribe": TRANSCRIBE_STEPS,
}


@dataclass(frozen=True)
class Runners:
    """What the worker can run. A job type without a runner is left queued."""

    plan: PlanRunner | None = None
    repurpose: RepurposeRunner | None = None
    review: ReviewRunner | None = None
    analyze: ReelRunner | None = None
    read_video: SourceReader | None = None  # for analyze jobs
    transcribe: TranscribeRunner | None = None
    read_source: SourceReader | None = None  # for repurpose jobs and transcribe audio
    delete_source: SourceDeleter | None = None  # removes a transcribe job's audio when done

    @property
    def types(self) -> list[str]:
        return [t for t in SUPPORTED_TYPES if getattr(self, t) is not None]


class JobFailed(Exception):
    """Fails the job with this message, shown to the user."""


def now() -> datetime:
    return datetime.now(UTC)


def _progress(step: str | None, completed: list[str]) -> dict:
    """jobs.progress: the step running now (None when idle or finished) and those done."""
    return {"step": step, "completed": completed}


def _step_reporter(db: Database, job: dict) -> Callable[[str], None]:
    """Writes jobs.progress as the crew moves between steps; also refreshes updatedAt,
    so a long-running job is not mistaken for a stale one."""
    steps = STEPS[job["type"]]

    def report(step: str) -> None:
        completed = list(steps[: steps.index(step)]) if step in steps else []
        try:
            db.jobs.update_one(
                {"_id": job["_id"], "status": "running"},
                {"$set": {"progress": _progress(step, completed), "updatedAt": now()}},
            )
        except Exception:  # noqa: BLE001 - progress is best effort; never fail the job over it
            log.warning("Could not record progress for job %s", job["_id"], exc_info=True)

    return report


def claim_next_job(
    db: Database, stale_after: timedelta, types: list[str] | None = None
) -> dict | None:
    """Atomically move the oldest runnable job to "running" and return it.

    A job stuck in "running" longer than stale_after (its worker died) is claimed again.
    """
    current = now()
    return db.jobs.find_one_and_update(
        {
            "type": {"$in": types if types is not None else SUPPORTED_TYPES},
            "$or": [
                {"status": "queued"},
                {"status": "running", "updatedAt": {"$lt": current - stale_after}},
            ],
        },
        _start_update(current),
        sort=[("createdAt", 1)],
        return_document=ReturnDocument.AFTER,
    )


def _start_update(current: datetime) -> dict:
    return {"$set": {"status": "running", "progress": _progress(None, []), "updatedAt": current}}


def claim_job(db: Database, job_id: ObjectId, types: list[str] | None = None) -> dict | None:
    """Move one named job from "queued" to "running" in a single update.

    Returns None if the job doesn't exist, isn't queued (finished, failed or already taken by
    another worker) or is a type this service can't run, so a job never runs twice.
    """
    return db.jobs.find_one_and_update(
        {
            "_id": job_id,
            "status": "queued",
            "type": {"$in": types if types is not None else SUPPORTED_TYPES},
        },
        _start_update(now()),
        return_document=ReturnDocument.AFTER,
    )


def _post_document(job: dict, draft: PostDraft, timestamp: datetime) -> dict:
    # posts has no call-to-action field, so it ends the script text.
    script = f"{draft.script.rstrip()}\n\nCTA: {draft.call_to_action}"
    return {
        "userId": job["userId"],
        "jobId": job["_id"],
        "idea": draft.idea,
        "hook": draft.hook,
        "script": script,
        "caption": draft.caption,
        "hashtags": draft.hashtags,
        "thumbnailIdeas": draft.thumbnail_ideas,
        "status": "draft",
        "createdAt": timestamp,
        "updatedAt": timestamp,
    }


def _finish(db: Database, job: dict, status: str, result: dict) -> None:
    update = {"status": status, "result": result, "updatedAt": now()}
    if status == "done":
        update["progress"] = _progress(None, list(STEPS[job["type"]]))
    # On failure progress is kept, so it shows which step the crew stopped at.
    db.jobs.update_one({"_id": job["_id"], "status": "running"}, {"$set": update})


def _save_posts(
    db: Database, job: dict, drafts: list[PostDraft], voice: BrandVoice | None
) -> list[dict]:
    """Writes draft posts and returns them for result.posts, each with voice_warnings:
    avoided words the crew used anyway, so the creator can edit before posting."""
    timestamp = now()
    # A reclaimed job may have written posts before its worker died; replace them.
    db.posts.delete_many({"jobId": job["_id"]})
    drafts = sorted(drafts, key=lambda p: p.day)
    inserted = db.posts.insert_many([_post_document(job, d, timestamp) for d in drafts])
    return [
        {
            **draft.model_dump(exclude_none=True),
            "postId": str(post_id),
            "voice_warnings": voice_warnings(draft, voice),
        }
        for draft, post_id in zip(drafts, inserted.inserted_ids, strict=True)
    ]


def _read_input[T: BaseModel](model: type[T], job: dict) -> T:
    try:
        return model.model_validate(job.get("input") or {})
    except ValidationError as err:
        raise JobFailed(f"Invalid job input: {err.errors()[0]['msg']}") from err


def _resolve_source(job_input: RepurposeInput, read_source: SourceReader | None) -> str:
    if job_input.text is not None:
        text = normalise(job_input.text)
    else:
        if read_source is None:
            raise JobFailed("This agents service can't read uploaded files.")
        try:
            raw = read_source(job_input.source.key)
        except SourceError as err:
            raise JobFailed(str(err)) from err
        text = source_text(raw, job_input.source.fileName or job_input.source.key)
    if not text:
        raise JobFailed("The source has no text to repurpose.")
    if len(text) > MAX_SOURCE_CHARS:
        raise JobFailed(
            f"The source is {len(text):,} characters after cleanup; "
            f"the limit is {MAX_SOURCE_CHARS:,}. Split it into parts."
        )
    return text


def recent_ideas(db: Database, job: dict) -> list[str]:
    """The user's post ideas from the last 14 days, newest first, without repeats.

    Posts this job wrote earlier (before a reclaim) are skipped; they get replaced anyway."""
    cutoff = now() - timedelta(days=IDEAS_LOOKBACK_DAYS)
    posts = db.posts.find(
        {"userId": job["userId"], "createdAt": {"$gte": cutoff}, "jobId": {"$ne": job["_id"]}},
        {"idea": 1},
        sort=[("createdAt", -1)],
        limit=MAX_PREVIOUS_IDEAS,
    )
    ideas = (" ".join(str(p.get("idea") or "").split()) for p in posts)
    return list(dict.fromkeys(idea for idea in ideas if idea))


def _run_plan(db: Database, job: dict, runners: Runners) -> dict:
    plan_input = _read_input(PlanInput, job).model_copy(
        update={"previous_ideas": recent_ideas(db, job)}
    )
    plan: WeekPlan = runners.plan(plan_input, _step_reporter(db, job))
    return {"posts": _save_posts(db, job, plan.posts, plan_input.voice)}


def _run_repurpose(db: Database, job: dict, runners: Runners) -> dict:
    job_input = _read_input(RepurposeInput, job)
    text = _resolve_source(job_input, runners.read_source)
    drafts: DraftSet = runners.repurpose(job_input, text, _step_reporter(db, job))
    posts = _save_posts(db, job, drafts.posts, job_input.voice)
    result = {"posts": posts, "sourceCharacters": len(text)}
    if drafts.note:
        result["note"] = drafts.note  # e.g. why there are fewer posts than requested
    if job_input.source:
        result["fileName"] = job_input.source.fileName
    return result


def _run_review(db: Database, job: dict, runners: Runners) -> dict:
    review_input = _read_input(ReviewInput, job)
    window = (job.get("input") or {}).get("window")
    if not has_logs(review_input):
        # Nothing to go on: say so rather than let the Reviewer invent advice.
        return {"needsLogs": True, "message": NEEDS_LOGS_MESSAGE, "window": window}
    review = runners.review(review_input, _step_reporter(db, job))
    try:
        review = check_review(review, review_input)
    except ReviewCheckFailed as err:
        raise JobFailed(str(err)) from err
    return review_result(review, review_input, window)


def _run_analyze(db: Database, job: dict, runners: Runners) -> dict:
    job_input = _read_input(AnalyzeInput, job)
    if runners.read_video is None:
        raise JobFailed("This agents service can't read uploaded videos.")
    try:
        video = runners.read_video(job_input.video.key)
    except SourceError as err:
        raise JobFailed(str(err)) from err
    if not video:
        raise JobFailed("The uploaded video is empty. Upload it again.")
    try:
        analysis = runners.analyze(job_input, video, _step_reporter(db, job))
    except ReelTimeout as err:
        raise JobFailed(str(err)) from err
    return analysis_result(analysis, job_input)


def _delete_audio(runners: Runners, key: str) -> None:
    if runners.delete_source is None:
        return
    try:
        runners.delete_source(key)
    except Exception:  # noqa: BLE001 - the API's sweep deletes it later; never fail the job
        log.warning("Could not delete audio %s", key, exc_info=True)


def _run_transcribe(db: Database, job: dict, runners: Runners) -> dict:
    job_input = _read_input(TranscribeInput, job)
    key = job_input.audioKey
    if not own_voice_key(key, job["userId"]):
        raise JobFailed("Invalid audio key.")
    if runners.read_source is None:
        raise JobFailed("This agents service can't read uploaded files.")
    try:
        try:
            audio = runners.read_source(key, max_bytes=MAX_AUDIO_BYTES)
        except SourceError as err:
            raise JobFailed(str(err)) from err
        text = runners.transcribe(job_input, audio, audio_mime(key), _step_reporter(db, job))
    finally:
        _delete_audio(runners, key)  # the clip is temporary: gone once the job is over
    # Silence or unintelligible audio gives an empty transcript, which is a result, not a failure.
    return {"text": text.strip()}


RUN = {
    "plan": _run_plan,
    "repurpose": _run_repurpose,
    "review": _run_review,
    "analyze": _run_analyze,
    "transcribe": _run_transcribe,
}


def process_job(db: Database, job: dict, runners: Runners) -> str:
    """Run the crew for one claimed job and record the outcome. Returns the final status."""
    try:
        result = RUN[job["type"]](db, job, runners)
    except JobFailed as err:
        _finish(db, job, "failed", {"error": str(err)})
        return "failed"
    except Exception as err:  # noqa: BLE001 - any crew/LLM failure fails the job, not the worker
        log.exception("%s job %s failed", job["type"].capitalize(), job["_id"])
        message = BUSY_MESSAGE if is_overloaded(err) else f"{type(err).__name__}: {err}"
        _finish(db, job, "failed", {"error": message})
        return "failed"
    _finish(db, job, "done", result)
    return "done"


def process_job_by_id(db: Database, raw_id: str, runners: Runners) -> str | None:
    """Claim the job with this id (from a queue message) and run it.

    Returns its final status, or None when it was skipped: a bad id, or a job that is
    missing, not queued any more, or claimed by another worker.
    """
    try:
        job_id = ObjectId(raw_id)
    except (InvalidId, TypeError):
        log.warning("Skipping queue message with an invalid job id: %r", raw_id)
        return None
    job = claim_job(db, job_id, runners.types)
    if job is None:
        log.info("Skipping job %s: not queued (done, taken or unknown)", job_id)
        return None
    log.info("Processing %s job %s", job["type"], job_id)
    return process_job(db, job, runners)


def process_next_job(db: Database, runners: Runners, stale_after: timedelta) -> str | None:
    """Claim and run one job. Returns its final status, or None if nothing was queued."""
    job = claim_next_job(db, stale_after, runners.types)
    if job is None:
        return None
    log.info("Processing %s job %s", job["type"], job["_id"])
    return process_job(db, job, runners)
