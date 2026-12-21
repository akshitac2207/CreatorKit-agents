from datetime import UTC, datetime, timedelta

from bson import ObjectId

from app.fake_crew import fake_week
from app.jobs import Runners, claim_job, claim_next_job, process_job_by_id, process_next_job

STALE = timedelta(minutes=15)


def test_claims_the_oldest_queued_plan_job(db, make_job):
    newer = make_job(age=timedelta(minutes=1))
    older = make_job(age=timedelta(minutes=5))

    job = claim_next_job(db, STALE)

    assert job["_id"] == older["_id"]
    assert job["status"] == "running"
    assert db.jobs.find_one({"_id": newer["_id"]})["status"] == "queued"


def test_skips_job_types_it_cannot_run(db, make_job):
    make_job(type_="other")
    assert claim_next_job(db, STALE) is None
    make_job(type_="review")
    make_job(type_="repurpose")
    assert claim_next_job(db, STALE, ["plan"]) is None


def test_does_not_take_a_fresh_running_job(db, make_job):
    make_job(status="running", updated_age=timedelta(minutes=1))
    assert claim_next_job(db, STALE) is None


def test_reclaims_a_stale_running_job(db, make_job):
    stuck = make_job(status="running", age=timedelta(hours=1), updated_age=timedelta(minutes=30))
    assert claim_next_job(db, STALE)["_id"] == stuck["_id"]


def test_ignores_finished_jobs(db, make_job):
    make_job(status="done")
    make_job(status="failed")
    assert claim_next_job(db, STALE) is None


def test_returns_none_when_queue_is_empty(db, fake_runner):
    assert process_next_job(db, Runners(plan=fake_runner), STALE) is None


def test_successful_job_writes_result_and_posts(db, make_job, fake_runner):
    job = make_job()

    assert process_next_job(db, Runners(plan=fake_runner), STALE) == "done"

    stored = db.jobs.find_one({"_id": job["_id"]})
    assert stored["status"] == "done"
    # Mongo keeps milliseconds, so compare against the inserted time truncated the same way.
    inserted = job["updatedAt"].replace(microsecond=job["updatedAt"].microsecond // 1000 * 1000)
    assert stored["updatedAt"] >= inserted
    result_posts = stored["result"]["posts"]
    assert [p["day"] for p in result_posts] == [1, 2, 3, 4, 5, 6, 7]
    assert result_posts[0]["hashtags"] == ["#fitness", "#HomeWorkout"]

    posts = list(db.posts.find({"jobId": job["_id"]}).sort("createdAt", 1))
    assert len(posts) == 7
    first = db.posts.find_one({"_id": ObjectId(result_posts[0]["postId"])})
    assert first["userId"] == job["userId"]
    assert first["status"] == "draft"
    assert first["hook"] == "Hook 1"
    assert first["script"] == "Script 1\n\nCTA: Follow for more"
    assert first["hashtags"] == ["#fitness", "#HomeWorkout"]

    assert fake_runner.calls[0].niche == "Home fitness"


def test_reprocessing_replaces_earlier_posts(db, make_job, fake_runner):
    job = make_job(status="running", age=timedelta(hours=1), updated_age=timedelta(minutes=30))
    db.posts.insert_one({"jobId": job["_id"], "idea": "left over from a crashed run"})

    process_next_job(db, Runners(plan=fake_runner), STALE)

    assert db.posts.count_documents({"jobId": job["_id"]}) == 7
    assert db.posts.count_documents({"idea": "left over from a crashed run"}) == 0


def test_crew_failure_marks_job_failed(db, make_job):
    job = make_job()

    def broken(_plan_input, on_step):
        on_step("trend-scout")
        on_step("script-writer")
        raise RuntimeError("model overloaded")

    assert process_next_job(db, Runners(plan=broken), STALE) == "failed"

    stored = db.jobs.find_one({"_id": job["_id"]})
    assert stored["status"] == "failed"
    assert stored["result"] == {"error": "RuntimeError: model overloaded"}
    # Progress is kept, so the UI can say which agent stopped.
    assert stored["progress"] == {"step": "script-writer", "completed": ["trend-scout"]}
    assert db.posts.count_documents({}) == 0


def test_invalid_input_fails_without_running_the_crew(db, make_job, fake_runner):
    job = make_job(input_={"niche": "", "goal": "x"})

    assert process_next_job(db, Runners(plan=fake_runner), STALE) == "failed"

    stored = db.jobs.find_one({"_id": job["_id"]})
    assert stored["result"]["error"].startswith("Invalid job input")
    assert fake_runner.calls == []


def test_claiming_resets_progress(db, make_job):
    job = make_job()
    db.jobs.update_one({"_id": job["_id"]}, {"$set": {"progress": {"step": "caption"}}})
    claimed = claim_next_job(db, STALE)
    assert claimed["progress"] == {"step": None, "completed": []}


def test_progress_is_recorded_as_each_step_starts(db, make_job):
    job = make_job()
    seen = []

    def runner(plan_input, on_step):
        for step in ("trend-scout", "script-writer", "caption"):
            on_step(step)
            seen.append(db.jobs.find_one({"_id": job["_id"]})["progress"])
        return fake_week(plan_input)

    assert process_next_job(db, Runners(plan=runner), STALE) == "done"
    assert seen == [
        {"step": "trend-scout", "completed": []},
        {"step": "script-writer", "completed": ["trend-scout"]},
        {"step": "caption", "completed": ["trend-scout", "script-writer"]},
    ]
    stored = db.jobs.find_one({"_id": job["_id"]})
    assert stored["progress"] == {
        "step": None,
        "completed": ["trend-scout", "script-writer", "caption"],
    }


def test_a_progress_write_failure_does_not_fail_the_job(db, make_job, fake_runner, monkeypatch):
    make_job()
    original = db.jobs.update_one

    def flaky(filter, update, *args, **kwargs):
        if "progress" in update.get("$set", {}) and "status" not in update["$set"]:
            raise ConnectionError("blip")
        return original(filter, update, *args, **kwargs)

    monkeypatch.setattr(db.jobs, "update_one", flaky)
    assert process_next_job(db, Runners(plan=fake_runner), STALE) == "done"


def test_plan_job_passes_the_last_14_days_of_the_users_ideas_to_the_crew(db, make_job, fake_runner):
    job = make_job()
    now = datetime.now(UTC)

    def post(idea, days_ago, user=job["userId"]):
        db.posts.insert_one(
            {"userId": user, "idea": idea, "createdAt": now - timedelta(days=days_ago)}
        )

    post("Recent idea", 2)
    post("Older recent idea", 13)
    post("Too old idea", 20)
    post("Someone else's idea", 1, user=ObjectId())

    process_next_job(db, Runners(plan=fake_runner), STALE)

    assert fake_runner.calls[0].previous_ideas == ["Recent idea", "Older recent idea"]


def test_claim_job_takes_a_queued_job_once(db, make_job):
    job = make_job()

    first = claim_job(db, job["_id"])
    second = claim_job(db, job["_id"])

    assert first["status"] == "running"
    assert second is None


def test_claim_job_skips_jobs_that_are_not_queued_or_not_runnable(db, make_job):
    running = make_job(status="running")
    done = make_job(status="done")
    other = make_job(type_="other")
    review = make_job(type_="review")

    assert claim_job(db, running["_id"]) is None
    assert claim_job(db, done["_id"]) is None
    assert claim_job(db, other["_id"]) is None
    assert claim_job(db, review["_id"], ["plan"]) is None
    assert claim_job(db, ObjectId()) is None
    assert db.jobs.find_one({"_id": done["_id"]})["status"] == "done"


def test_process_job_by_id_runs_a_queued_job_and_skips_it_the_second_time(
    db, make_job, fake_runner
):
    job = make_job()
    runners = Runners(plan=fake_runner)

    assert process_job_by_id(db, str(job["_id"]), runners) == "done"
    assert process_job_by_id(db, str(job["_id"]), runners) is None
    assert len(fake_runner.calls) == 1


def test_process_job_by_id_ignores_bad_ids(db, fake_runner):
    runners = Runners(plan=fake_runner)

    assert process_job_by_id(db, "not-an-object-id", runners) is None
    assert process_job_by_id(db, str(ObjectId()), runners) is None
    assert fake_runner.calls == []


def test_a_job_running_for_5_minutes_is_not_reclaimed_with_the_default_setting(db, make_job):
    from app.config import load_settings

    make_job(status="running", age=timedelta(minutes=5), updated_age=timedelta(minutes=5))
    stale_after = timedelta(minutes=load_settings().stale_job_minutes)

    assert stale_after >= timedelta(minutes=15)
    assert claim_next_job(db, stale_after) is None


def test_stale_job_minutes_is_read_from_the_environment(monkeypatch):
    from app.config import load_settings

    monkeypatch.delenv("STALE_JOB_MINUTES", raising=False)
    monkeypatch.delenv("JOB_STALE_MINUTES", raising=False)
    assert load_settings().stale_job_minutes == 15

    monkeypatch.setenv("JOB_STALE_MINUTES", "20")
    assert load_settings().stale_job_minutes == 20

    monkeypatch.setenv("STALE_JOB_MINUTES", "30")
    assert load_settings().stale_job_minutes == 30
