from datetime import timedelta

from bson import ObjectId

from app.crew import build_llm, build_plan_crew, build_repurpose_crew
from app.fake_crew import fake_repurpose, fake_week
from app.jobs import Runners, process_next_job
from app.schemas import BrandVoice, PlanInput, PostDraft, RepurposeInput, WeekPlan
from app.voice import avoided_words_in

STALE = timedelta(minutes=15)
PROFILE = {"niche": "Home fitness", "goal": "Grow to 10k", "platforms": ["tiktok"]}
VOICE = BrandVoice(samplePhrases=["Real talk:"], wordsToAvoid=["routine", "save"])
TEXT = "Most people skip the warm-up. Start with two minutes of marching. Then ten slow squats."


def draft(**changes):
    base = dict(
        day=1,
        platform="tiktok",
        idea="Idea",
        hook="Hook",
        script="Script",
        call_to_action="Follow",
        caption="Caption",
        hashtags=["#fitness"],
    )
    return PostDraft(**{**base, **changes})


def test_thumbnail_ideas_are_tidied_and_capped_at_three():
    post = draft(
        thumbnail_ideas=["  Five   minutes ", "", "five minutes", "Do this", "x" * 80, "4th"]
    )
    assert post.thumbnail_ideas == ["Five minutes", "Do this", "x" * 60]
    assert draft().thumbnail_ideas == []


def test_both_caption_tasks_ask_for_thumbnail_ideas():
    llm = build_llm("gemini/gemini-3.8-flash", "k", 16000)
    for crew in (build_plan_crew(llm), build_repurpose_crew(llm)):
        captions = crew.tasks[-1]
        assert captions.agent.role == "Caption agent"
        assert "3 short thumbnail text ideas" in captions.description
        assert "thumbnail_ideas" in captions.expected_output
        assert all("thumbnail" not in t.description for t in crew.tasks[:-1])


def test_fake_crews_give_three_thumbnail_ideas_per_post():
    for posts in (
        fake_week(PlanInput(**PROFILE)).posts,
        fake_repurpose(RepurposeInput(count=4, text=TEXT), TEXT).posts,
    ):
        assert all(len(p.thumbnail_ideas) == 3 for p in posts)
        assert all(1 <= len(t.split()) <= 6 for p in posts for t in p.thumbnail_ideas)


def test_fake_thumbnail_ideas_follow_the_voice():
    for posts in (
        fake_week(PlanInput(**PROFILE, voice=VOICE)).posts,
        fake_repurpose(RepurposeInput(count=3, text=TEXT, voice=VOICE), TEXT).posts,
    ):
        assert all(p.thumbnail_ideas[0].startswith("Real talk:") for p in posts)
        assert all(avoided_words_in(p, VOICE.wordsToAvoid) == [] for p in posts)
    # Day 1's stock line is "Save this": scrubbed to "this", the voice keeps it short.
    assert fake_week(PlanInput(**PROFILE, voice=VOICE)).posts[0].thumbnail_ideas[2] == "this"


def test_jobs_store_thumbnail_ideas_on_posts_and_in_the_result(db, make_job):
    job = make_job(input_={**PROFILE, "voice": VOICE.model_dump()})

    def runner(plan_input, on_step):
        posts = fake_week(PlanInput(**PROFILE)).posts
        posts[0] = posts[0].model_copy(update={"thumbnail_ideas": ["My routine", "Go", "Now"]})
        return WeekPlan(posts=posts)

    assert process_next_job(db, Runners(plan=runner), STALE) == "done"

    result = db.jobs.find_one({"_id": job["_id"]})["result"]["posts"]
    assert result[0]["thumbnail_ideas"] == ["My routine", "Go", "Now"]
    assert "routine" in result[0]["voice_warnings"]
    stored = db.posts.find_one({"_id": ObjectId(result[0]["postId"])})
    assert stored["thumbnailIdeas"] == ["My routine", "Go", "Now"]
    assert all(len(p["thumbnailIdeas"]) == 3 for p in db.posts.find({"jobId": job["_id"]}))
