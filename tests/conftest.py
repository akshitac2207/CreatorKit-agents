import os
from datetime import UTC, datetime, timedelta

import mongomock
import pytest
from bson import ObjectId

# Tests never call a model. Set these before app/ loads .env so the real key stays unused.
os.environ.setdefault("GEMINI_API_KEY", "test-key")
os.environ.setdefault("LLM_MODEL", "gemini/gemini-3.8-flash")

from app.schemas import PlanInput, PostDraft, WeekPlan  # noqa: E402


@pytest.fixture
def db():
    return mongomock.MongoClient(tz_aware=True).db


@pytest.fixture
def make_job(db):
    """Insert a job the way api/ does and return its document."""

    def _make(
        type_="plan",
        status="queued",
        input_=None,
        age=timedelta(0),
        updated_age=None,
    ):
        created = datetime.now(UTC) - age
        doc = {
            "userId": ObjectId(),
            "type": type_,
            "status": status,
            "input": input_
            if input_ is not None
            else {"niche": "Home fitness", "goal": "Grow to 10k", "platforms": ["tiktok"]},
            "result": None,
            "createdAt": created,
            "updatedAt": created if updated_age is None else datetime.now(UTC) - updated_age,
        }
        doc["_id"] = db.jobs.insert_one(doc).inserted_id
        return doc

    return _make


def fake_week(plan_input: PlanInput) -> WeekPlan:
    platform = plan_input.platforms[0] if plan_input.platforms else "tiktok"
    return WeekPlan(
        posts=[
            PostDraft(
                day=day,
                platform=platform,
                idea=f"{plan_input.niche} idea {day}",
                hook=f"Hook {day}",
                script=f"Script {day}",
                call_to_action="Follow for more",
                caption=f"Caption {day}",
                hashtags=["fitness", "#HomeWorkout", "fitness"],
            )
            for day in (3, 1, 2, 4, 5, 6, 7)
        ]
    )


@pytest.fixture
def fake_runner():
    calls = []

    def run(plan_input: PlanInput, on_step) -> WeekPlan:
        calls.append(plan_input)
        for step in run.steps:
            on_step(step)
        return fake_week(plan_input)

    run.calls = calls
    run.steps = ["trend-scout", "script-writer", "caption"]
    return run
