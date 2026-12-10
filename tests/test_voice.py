from datetime import timedelta

from app.crew import build_llm, build_plan_crew, build_repurpose_crew
from app.fake_crew import fake_repurpose, fake_week
from app.jobs import Runners, process_next_job
from app.schemas import BrandVoice, PlanInput, PostDraft, RepurposeInput
from app.voice import NO_VOICE, avoided_words_in, scrub, voice_brief

STALE = timedelta(minutes=15)
VOICE = BrandVoice(
    tone="Warm, direct, a little funny",
    samplePhrases=["Real talk:", "Here's the thing:"],
    wordsToAvoid=["routine", "no excuses", "dailytips"],
)
PROFILE = {"niche": "Home fitness", "goal": "Grow to 10k", "platforms": ["tiktok"]}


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


def test_brief_lists_tone_phrases_and_words_to_avoid():
    brief = voice_brief(VOICE)
    assert "Tone: Warm, direct, a little funny" in brief
    assert '"Real talk:"; "Here\'s the thing:"' in brief
    assert (
        "Never use these words or phrases anywhere, hashtags included: routine, no excuses" in brief
    )


def test_brief_without_a_voice():
    assert voice_brief(None) == NO_VOICE
    assert voice_brief(BrandVoice()) == NO_VOICE
    assert voice_brief(BrandVoice(wordsToAvoid=["grind"])).startswith("- Never use")


def test_avoided_words_match_whole_words_and_phrases_in_any_case_and_hashtags():
    post = draft(
        hook="My ROUTINE is simple",
        script="No Excuses, just gymnastics.",
        hashtags=["#fitness", "#Hustle"],
    )
    words = ["routine", "no excuses", "gym", "hustle", "grind"]
    assert avoided_words_in(post, words) == ["routine", "no excuses", "hustle"]
    assert avoided_words_in(draft(), words) == []


def test_scrub_removes_words_and_tidies_spacing():
    assert scrub("My routine , no excuses!", ["routine", "No excuses"]) == "My,!"
    assert scrub("Routines stay", ["routine"]) == "Routines stay"


def test_every_task_in_both_crews_gets_the_voice():
    llm = build_llm("gemini/gemini-3.8-flash", "k", 16000)
    for crew in (build_plan_crew(llm), build_repurpose_crew(llm)):
        assert all("{voice}" in task.description for task in crew.tasks)


def text_of(posts):
    return " ".join(
        " ".join([p.idea, p.hook, p.script, p.call_to_action, p.caption, *p.hashtags])
        for p in posts
    ).lower()


def test_fake_week_uses_the_voice():
    week = fake_week(PlanInput(**PROFILE, voice=VOICE)).posts

    assert week[0].hook.startswith("Real talk:")
    assert week[1].hook.startswith("Here's the thing:")
    assert week[0].caption.endswith("(Tone: Warm, direct, a little funny)")
    assert all(avoided_words_in(p, VOICE.wordsToAvoid) == [] for p in week)
    # The unvoiced week does use them, so the scrubbing is doing the work.
    plain = fake_week(PlanInput(**PROFILE)).posts
    assert "routine" in text_of(plain) and "#dailytips" in text_of(plain)


def test_fake_repurpose_uses_the_voice():
    text = "Skip the routine and you pay later. Warm up for two minutes first. Then squat."
    drafts = fake_repurpose(RepurposeInput(count=3, text=text, voice=VOICE), text).posts

    assert drafts[0].hook.startswith("Real talk:")
    assert "(Tone: Warm, direct, a little funny)" in drafts[0].caption
    assert all(avoided_words_in(p, VOICE.wordsToAvoid) == [] for p in drafts)


def test_jobs_flag_avoided_words_the_crew_used(db, make_job):
    voice = VOICE.model_dump()
    job = make_job(input_={**PROFILE, "voice": voice})

    def leaky(plan_input, on_step):
        assert plan_input.voice == VOICE
        return fake_week(PlanInput(**PROFILE))  # unvoiced: still says "routine"

    assert process_next_job(db, Runners(plan=leaky), STALE) == "done"
    posts = db.jobs.find_one({"_id": job["_id"]})["result"]["posts"]
    assert posts[0]["voice_warnings"] == ["routine", "no excuses", "dailytips"]
    assert any(p["voice_warnings"] == ["dailytips"] for p in posts)


def test_jobs_without_a_voice_have_no_warnings(db, make_job, fake_runner):
    job = make_job()
    assert process_next_job(db, Runners(plan=fake_runner), STALE) == "done"
    posts = db.jobs.find_one({"_id": job["_id"]})["result"]["posts"]
    assert all(p["voice_warnings"] == [] for p in posts)
