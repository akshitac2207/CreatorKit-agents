from datetime import timedelta
from types import SimpleNamespace

from crewai.tasks.task_output import TaskOutput

import app.crew as crew_module
from app.crew import build_llm, build_repurpose_crew, make_quote_guardrail, with_grounding
from app.fake_crew import fake_repurpose
from app.grounding import MAX_QUOTE_WORDS, clip_quote, ground_cuts, quote_in_source
from app.jobs import Runners, process_next_job
from app.schemas import Cut, CutList, DraftSet, PostDraft, RepurposeInput

STALE = timedelta(minutes=15)
SOURCE = (
    "Most people skip the warm-up. Two minutes of mobility saves your knees later, and it "
    "costs nothing. I tell every client the same thing: don't chase soreness, chase form. "
    "Sleep is where the muscle actually gets built."
)


def cut(day, quote, idea="Idea"):
    return Cut(
        day=day,
        idea=idea,
        source_quote=quote,
        platform="tiktok",
        hook="Hook",
        script="Script",
        call_to_action="Follow",
    )


def post(day):
    return PostDraft(
        day=day,
        platform="tiktok",
        idea=f"Idea {day}",
        hook="Hook",
        script="Script",
        call_to_action="Follow",
        caption="Caption",
        hashtags=["#fitness"],
    )


def test_quotes_match_on_words_not_on_punctuation_or_case():
    assert quote_in_source("Two minutes of mobility saves your knees later", SOURCE)
    assert quote_in_source("“don’t chase soreness — chase FORM”", SOURCE)
    assert quote_in_source("most people skip the warm up...", SOURCE)
    assert not quote_in_source("Two minutes of mobility cures your knees", SOURCE)
    assert not quote_in_source("people skip warm-up", SOURCE)  # words missing in between
    assert not quote_in_source("", SOURCE)
    assert not quote_in_source("   ...   ", SOURCE)


def test_quotes_are_cut_to_25_words_and_stay_in_the_source():
    long_source = " ".join(f"word{i}" for i in range(60))
    quote = " ".join(f"word{i}" for i in range(10, 50))

    clipped = clip_quote(quote)

    assert len(clipped.split()) == MAX_QUOTE_WORDS
    assert quote_in_source(clipped, long_source)


def test_ground_cuts_keeps_real_quotes_and_drops_invented_ones():
    cuts = CutList(
        cuts=[cut(1, "Sleep is where the muscle actually gets built"), cut(2, "Protein wins")]
    )

    kept, dropped = ground_cuts(cuts, SOURCE)

    assert [c.day for c in kept.cuts] == [1]
    assert [c.day for c in dropped] == [2]


def output_of(cuts):
    return TaskOutput(
        description="d", raw=cuts.model_dump_json(), pydantic=cuts, agent="Repurposer"
    )


def test_guardrail_accepts_cuts_whose_quotes_are_in_the_source():
    check = make_quote_guardrail(SOURCE)
    good = CutList(cuts=[cut(1, "Two minutes of mobility saves your knees later")])

    ok, result = check(output_of(good))

    assert ok and result.cuts[0].day == 1


def test_guardrail_asks_once_then_drops_cuts_that_are_still_wrong():
    check = make_quote_guardrail(SOURCE)
    mixed = CutList(
        cuts=[cut(1, "Sleep is where the muscle actually gets built"), cut(2, "Made up")]
    )

    ok, feedback = check(output_of(mixed))
    assert not ok
    assert '"Made up"' in feedback and "word for word" in feedback

    ok, result = check(output_of(mixed))  # the retry still has the bad quote
    assert ok
    assert [c.day for c in result.cuts] == [1]
    assert "1 post(s) were left out" in result.note


def test_guardrail_fails_when_no_quote_is_in_the_source_after_the_retry():
    check = make_quote_guardrail(SOURCE)
    bad = CutList(cuts=[cut(1, "Invented one"), cut(2, "Invented two")])

    assert check(output_of(bad))[0] is False
    ok, message = check(output_of(bad))

    assert ok is False and "None of the quotes" in message


def test_the_repurposer_task_is_retried_once_with_feedback_through_crewai(monkeypatch):
    crew = build_repurpose_crew(build_llm("gemini/gemini-3.8-flash", "k", 1000), source=SOURCE)
    task = crew.tasks[0]
    assert task.guardrail_max_retries == 1
    good = CutList(cuts=[cut(1, "Two minutes of mobility saves your knees later")])
    retries = []

    def execute_task(task, context=None, tools=None):
        retries.append(context)
        return good  # the retry fixes the quote

    monkeypatch.setattr(
        type(task.agent), "execute_task", lambda self, **kw: execute_task(**kw), raising=False
    )
    first = output_of(CutList(cuts=[cut(1, "A quote nobody said")]))

    result = task._invoke_guardrail_function(first, task.agent, [], task.guardrail)

    assert len(retries) == 1
    assert "A quote nobody said" in retries[0]
    assert result.pydantic.cuts[0].source_quote == "Two minutes of mobility saves your knees later"


def test_the_repurpose_prompt_demands_source_only_facts_quotes_and_fewer_posts():
    crew = build_repurpose_crew(build_llm("gemini/gemini-3.8-flash", "k", 1000), source=SOURCE)
    prompt = crew.tasks[0].description

    assert "Use only facts, numbers and claims that are in the source" in prompt
    assert "at most 25 words copied word for word" in prompt
    assert "return fewer cuts" in prompt and "say why in note" in prompt


def test_without_a_source_the_crew_has_no_guardrail():
    crew = build_repurpose_crew(build_llm("gemini/gemini-3.8-flash", "k", 1000))

    assert crew.tasks[0].guardrail is None


def test_with_grounding_adds_quotes_by_day_and_explains_fewer_posts():
    cuts = CutList(cuts=[cut(1, "Sleep is where the muscle actually gets built"), cut(2, "Q2")])
    drafts = DraftSet(posts=[post(1), post(2)])

    grounded = with_grounding(drafts, cuts, requested=5)

    assert [p.sourceQuote for p in grounded.posts] == [
        "Sleep is where the muscle actually gets built",
        "Q2",
    ]
    assert "asked for 5 posts" in grounded.note and "only had material for 2" in grounded.note
    keeps_the_models_reason = with_grounding(drafts, CutList(cuts=cuts.cuts, note="Short talk."), 5)
    assert keeps_the_models_reason.note == "Short talk."
    assert with_grounding(drafts, cuts, requested=2).note == ""


def test_the_runner_passes_the_source_and_returns_posts_with_quotes_and_a_note(monkeypatch):
    seen = {}
    cuts = CutList(cuts=[cut(1, "Two minutes of mobility saves your knees later")], note="Thin.")
    output = SimpleNamespace(
        pydantic=DraftSet(posts=[post(1)]),
        tasks_output=[SimpleNamespace(pydantic=cuts)],
    )

    class FakeCrew:
        def kickoff(self, inputs):
            return output

    def build(llm, on_step=None, source=None):
        seen["source"] = source
        return FakeCrew()

    monkeypatch.setattr(crew_module, "build_repurpose_crew", build)
    run = crew_module.make_repurpose_runner("gemini/gemini-3.8-flash", "k", 1000)

    drafts = run(RepurposeInput(count=4, text=SOURCE), SOURCE, lambda _s: None)

    assert seen["source"] == SOURCE
    assert drafts.posts[0].sourceQuote == "Two minutes of mobility saves your knees later"
    assert drafts.note == "Thin."


def test_job_result_has_source_quotes_and_the_note(db, make_job):
    job = make_job(type_="repurpose", input_={"count": 5, "text": SOURCE})

    def thin(job_input, text, on_step):
        drafts = fake_repurpose(job_input.model_copy(update={"count": 3}), text)
        return drafts.model_copy(update={"note": "The source only had three ideas."})

    status = process_next_job(db, Runners(repurpose=thin), STALE)

    result = db.jobs.find_one({"_id": job["_id"]})["result"]
    assert status == "done"
    assert result["note"] == "The source only had three ideas."
    assert len(result["posts"]) == 3
    assert all(
        p["sourceQuote"] and quote_in_source(p["sourceQuote"], SOURCE) for p in result["posts"]
    )


def test_plan_results_have_no_source_quote(db, make_job, fake_runner):
    job = make_job()

    process_next_job(db, Runners(plan=fake_runner), STALE)

    posts = db.jobs.find_one({"_id": job["_id"]})["result"]["posts"]
    assert all("sourceQuote" not in p for p in posts)


def test_fake_repurpose_quotes_come_from_the_text():
    drafts = fake_repurpose(RepurposeInput(count=3, text=SOURCE), SOURCE).posts

    assert all(p.sourceQuote and quote_in_source(p.sourceQuote, SOURCE) for p in drafts)
    assert all(len(p.sourceQuote.split()) <= MAX_QUOTE_WORDS for p in drafts)
