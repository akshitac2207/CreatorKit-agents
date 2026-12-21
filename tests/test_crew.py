from app.crew import (
    CREATIVE_TEMPERATURE,
    PLAN_STEPS,
    build_llm,
    build_plan_crew,
    previous_ideas_brief,
)
from app.schemas import IdeaList, PostDraft, ScriptList, WeekPlan


def test_plan_crew_runs_three_agents_in_order():
    crew = build_plan_crew(build_llm("gemini/gemini-3.8-flash", "test-key", 16000))

    assert [a.role for a in crew.agents] == ["Trend-scout", "Script-writer", "Caption agent"]
    ideas, scripts, captions = crew.tasks
    assert [t.agent.role for t in crew.tasks] == ["Trend-scout", "Script-writer", "Caption agent"]
    assert (ideas.output_pydantic, scripts.output_pydantic, captions.output_pydantic) == (
        IdeaList,
        ScriptList,
        WeekPlan,
    )
    assert scripts.context == [ideas]
    assert captions.context == [ideas, scripts]
    assert "{niche}" in ideas.description


def test_llm_uses_gemini_with_the_given_key_and_token_cap(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "should-not-be-used")
    llm = build_llm("gemini/gemini-3.8-flash", "gemini-key", 16000)

    assert type(llm).__name__ == "GeminiCompletion"
    assert llm.model == "gemini-3.8-flash"
    assert llm.api_key == "gemini-key"
    assert llm.max_output_tokens == 16000


def test_hashtags_are_normalised():
    post = PostDraft(
        day=1,
        platform="tiktok",
        idea="i",
        hook="h",
        script="s",
        call_to_action="c",
        caption="c",
        hashtags=[" #home workout", "HomeWorkout", "", "#fitness"],
    )
    assert post.hashtags == ["#homeworkout", "#fitness"]


def test_crew_reports_the_next_step_as_each_task_finishes():
    steps = []
    crew = build_plan_crew(build_llm("gemini/gemini-3.8-flash", "test-key", 16000), steps.append)

    for _ in crew.tasks:
        crew.task_callback(object())

    assert steps == list(PLAN_STEPS[1:])


def test_trend_scout_prompt_lists_the_previous_ideas():
    crew = build_plan_crew(build_llm("gemini/gemini-3.8-flash", "test-key", 16000))
    ideas_task = crew.tasks[0]
    inputs = {
        "niche": "Home fitness",
        "goal": "Grow",
        "platforms": "tiktok",
        "voice": "",
        "previous_ideas": previous_ideas_brief(["5-minute starter routine", "3 squat myths"]),
    }

    prompt = ideas_task.description.format_map(inputs)

    assert "Do not repeat or closely paraphrase" in prompt
    assert "- 5-minute starter routine" in prompt
    assert "- 3 squat myths" in prompt


def test_trend_scout_prompt_has_no_avoid_section_without_previous_ideas():
    assert previous_ideas_brief([]) == ""


def test_trend_scout_and_script_writer_run_hotter_than_the_caption_agent():
    model = "gemini/gemini-3.8-flash"
    llm = build_llm(model, "test-key", 16000)
    creative = build_llm(model, "test-key", 16000, CREATIVE_TEMPERATURE)

    scout, writer, caption = build_plan_crew(llm, creative_llm=creative).agents

    assert scout.llm.temperature == writer.llm.temperature == CREATIVE_TEMPERATURE
    assert CREATIVE_TEMPERATURE > 1.0
    assert caption.llm.temperature is None
