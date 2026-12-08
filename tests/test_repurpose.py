from datetime import timedelta

from app.crew import REPURPOSE_STEPS, build_llm, build_repurpose_crew, tidy_drafts
from app.fake_crew import fake_repurpose, make_fake_repurpose_runner
from app.jobs import Runners, process_next_job
from app.schemas import CutList, DraftSet, RepurposeInput
from app.storage import SourceError

STALE = timedelta(minutes=15)
TRANSCRIPT = (
    "Most people skip the warm-up and pay for it later. "
    "Start with two minutes of easy marching on the spot. "
    "Then add ten slow squats to wake up your hips. "
    "Finish with arm circles, ten each way. "
    "Do this every morning for a week and notice the difference. "
    "Your joints will thank you on heavy days."
)
PROFILE = {"niche": "Home fitness", "goal": "Grow to 10k", "platforms": ["tiktok", "youtube"]}


def repurpose_job(make_job, **input_):
    return make_job(type_="repurpose", input_={"count": 3, **PROFILE, **input_})


def recording_runner():
    calls = []

    def run(job_input, text, on_step):
        calls.append((job_input, text))
        for step in REPURPOSE_STEPS:
            on_step(step)
        return fake_repurpose(job_input, text)

    run.calls = calls
    return run


def test_pasted_text_becomes_drafts_and_posts(db, make_job):
    job = repurpose_job(make_job, text=f"  {TRANSCRIPT}  ")
    runner = recording_runner()

    assert process_next_job(db, Runners(repurpose=runner), STALE) == "done"

    stored = db.jobs.find_one({"_id": job["_id"]})
    assert stored["status"] == "done"
    assert stored["progress"] == {"step": None, "completed": list(REPURPOSE_STEPS)}
    posts = stored["result"]["posts"]
    assert [p["day"] for p in posts] == [1, 2, 3]
    assert stored["result"]["sourceCharacters"] == len(TRANSCRIPT)
    assert db.posts.count_documents({"jobId": job["_id"], "status": "draft"}) == 3
    job_input, text = runner.calls[0]
    assert job_input.count == 3 and job_input.niche == "Home fitness"
    assert text == TRANSCRIPT


def test_uploaded_subtitles_are_read_and_cleaned(db, make_job):
    srt = (
        "1\n00:00:01,000 --> 00:00:02,000\nWarm up first.\n\n"
        "2\n00:00:02,000 --> 00:00:04,000\nThen squat.\n"
    )
    files = {"uploads/u1/a.srt": srt.encode()}
    job = repurpose_job(make_job, source={"key": "uploads/u1/a.srt", "fileName": "Ep 1.srt"})
    runner = recording_runner()

    status = process_next_job(db, Runners(repurpose=runner, read_source=files.__getitem__), STALE)

    assert status == "done"
    assert runner.calls[0][1] == "Warm up first. Then squat."
    assert db.jobs.find_one({"_id": job["_id"]})["result"]["fileName"] == "Ep 1.srt"


def test_unreadable_or_oversized_sources_fail_with_a_clear_message(db, make_job):
    def missing(_key):
        raise SourceError("The uploaded file was not found. Upload it again.")

    job = repurpose_job(make_job, source={"key": "uploads/u1/gone.txt"})
    runner = recording_runner()
    assert process_next_job(db, Runners(repurpose=runner, read_source=missing), STALE) == "failed"
    assert db.jobs.find_one({"_id": job["_id"]})["result"] == {
        "error": "The uploaded file was not found. Upload it again."
    }

    long_job = repurpose_job(make_job, text="word " * 12_000)
    assert process_next_job(db, Runners(repurpose=runner), STALE) == "failed"
    assert "limit is 50,000" in db.jobs.find_one({"_id": long_job["_id"]})["result"]["error"]
    assert runner.calls == []


def test_invalid_repurpose_input_fails(db, make_job):
    job = repurpose_job(make_job, count=40, text="hi there friend")
    assert process_next_job(db, Runners(repurpose=recording_runner()), STALE) == "failed"
    assert "Invalid job input" in db.jobs.find_one({"_id": job["_id"]})["result"]["error"]


def test_repurpose_jobs_wait_when_no_repurpose_runner_is_configured(db, make_job, fake_runner):
    job = repurpose_job(make_job, text=TRANSCRIPT)
    assert process_next_job(db, Runners(plan=fake_runner), STALE) is None
    assert db.jobs.find_one({"_id": job["_id"]})["status"] == "queued"


def test_repurpose_crew_is_repurposer_then_caption_agent():
    steps = []
    crew = build_repurpose_crew(build_llm("gemini/gemini-3.8-flash", "k", 16000), steps.append)

    assert [a.role for a in crew.agents] == ["Repurposer", "Caption agent"]
    cuts, captions = crew.tasks
    assert (cuts.output_pydantic, captions.output_pydantic) == (CutList, DraftSet)
    assert captions.context == [cuts]
    assert "{source}" in cuts.description and "{count}" in cuts.description
    for _ in crew.tasks:
        crew.task_callback(object())
    assert steps == ["caption"]


def test_tidy_drafts_orders_trims_and_renumbers():
    drafts = fake_repurpose(RepurposeInput(count=5, text=TRANSCRIPT), TRANSCRIPT)
    shuffled = DraftSet(posts=list(reversed(drafts.posts)))
    tidy = tidy_drafts(shuffled, 3)
    assert [p.day for p in tidy.posts] == [1, 2, 3]
    assert tidy.posts[0].idea == drafts.posts[0].idea


def test_fake_repurpose_cuts_the_requested_number_from_the_text():
    job_input = RepurposeInput(count=4, text=TRANSCRIPT, platforms=["tiktok", "instagram"])
    steps = []
    drafts = make_fake_repurpose_runner(0)(job_input, TRANSCRIPT, steps.append)

    assert steps == list(REPURPOSE_STEPS)
    assert len(drafts.posts) == 4
    assert drafts.posts[0].hook.startswith("Most people skip the warm-up")
    assert [p.platform for p in drafts.posts] == ["tiktok", "instagram", "tiktok", "instagram"]
    # More posts than sentences still gives the requested count.
    short = fake_repurpose(RepurposeInput(count=10, text="x"), "Just one short line here.")
    assert len(short.posts) == 10
