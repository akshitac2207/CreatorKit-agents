"""Claiming queued jobs and writing results back, using the collections api/ defines."""

import logging
from datetime import UTC, datetime, timedelta

from pydantic import ValidationError
from pymongo import ReturnDocument
from pymongo.database import Database

from app.crew import PlanRunner
from app.schemas import PlanInput, WeekPlan

log = logging.getLogger(__name__)

# Job types this service can run today; repurpose and review jobs stay queued.
SUPPORTED_TYPES = ["plan"]


def now() -> datetime:
    return datetime.now(UTC)


def claim_next_job(db: Database, stale_after: timedelta) -> dict | None:
    """Atomically move the oldest runnable job to "running" and return it.

    A job stuck in "running" longer than stale_after (its worker died) is claimed again.
    """
    current = now()
    return db.jobs.find_one_and_update(
        {
            "type": {"$in": SUPPORTED_TYPES},
            "$or": [
                {"status": "queued"},
                {"status": "running", "updatedAt": {"$lt": current - stale_after}},
            ],
        },
        {"$set": {"status": "running", "updatedAt": current}},
        sort=[("createdAt", 1)],
        return_document=ReturnDocument.AFTER,
    )


def _post_document(job: dict, draft, timestamp: datetime) -> dict:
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
        "status": "draft",
        "createdAt": timestamp,
        "updatedAt": timestamp,
    }


def _finish(db: Database, job: dict, status: str, result: dict) -> None:
    db.jobs.update_one(
        {"_id": job["_id"], "status": "running"},
        {"$set": {"status": status, "result": result, "updatedAt": now()}},
    )


def process_plan_job(db: Database, job: dict, run_plan: PlanRunner) -> str:
    """Run the plan crew for one claimed job. Returns the final status."""
    try:
        plan_input = PlanInput.model_validate(job.get("input") or {})
    except ValidationError as err:
        _finish(db, job, "failed", {"error": f"Invalid job input: {err.errors()[0]['msg']}"})
        return "failed"

    try:
        plan: WeekPlan = run_plan(plan_input)
    except Exception as err:  # noqa: BLE001 - any crew/LLM failure fails the job, not the worker
        log.exception("Plan job %s failed", job["_id"])
        _finish(db, job, "failed", {"error": f"{type(err).__name__}: {err}"})
        return "failed"

    timestamp = now()
    # A reclaimed job may have written posts before its worker died; replace them.
    db.posts.delete_many({"jobId": job["_id"]})
    drafts = sorted(plan.posts, key=lambda p: p.day)
    inserted = db.posts.insert_many([_post_document(job, d, timestamp) for d in drafts])

    result = {
        "posts": [
            {**draft.model_dump(), "postId": str(post_id)}
            for draft, post_id in zip(drafts, inserted.inserted_ids, strict=True)
        ]
    }
    _finish(db, job, "done", result)
    return "done"


def process_next_job(db: Database, run_plan: PlanRunner, stale_after: timedelta) -> str | None:
    """Claim and run one job. Returns its final status, or None if nothing was queued."""
    job = claim_next_job(db, stale_after)
    if job is None:
        return None
    log.info("Processing %s job %s", job["type"], job["_id"])
    return process_plan_job(db, job, run_plan)
