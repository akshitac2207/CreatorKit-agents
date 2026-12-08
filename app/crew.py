"""The plan crew: Trend-scout -> Script-writer -> Caption agent, run in sequence."""

from collections.abc import Callable

from crewai import LLM, Agent, Crew, Process, Task

from app.schemas import DAYS_PER_PLAN, IdeaList, PlanInput, ScriptList, WeekPlan

# Progress keys for the plan crew, in run order; the web app shows one row per step.
PLAN_STEPS = ("trend-scout", "script-writer", "caption")

# Called with a PLAN_STEPS key when that step starts.
StepReporter = Callable[[str], None]
PlanRunner = Callable[[PlanInput, StepReporter], WeekPlan]


def _ignore_step(_step: str) -> None:
    pass


def _next_step_callback(on_step: StepReporter) -> Callable[[object], None]:
    """A Crew task_callback that reports the next step each time a task finishes."""
    finished = 0

    def callback(_task_output: object) -> None:
        nonlocal finished
        finished += 1
        if finished < len(PLAN_STEPS):
            on_step(PLAN_STEPS[finished])

    return callback


def build_llm(model: str, api_key: str, max_tokens: int) -> LLM:
    # Pass the key explicitly: CrewAI would otherwise prefer GOOGLE_API_KEY if one is set.
    return LLM(model=model, api_key=api_key, max_output_tokens=max_tokens)


def build_plan_crew(llm: LLM, on_step: StepReporter = _ignore_step) -> Crew:
    trend_scout = Agent(
        role="Trend-scout",
        goal="Find a week of timely, specific post ideas that fit the creator's niche and goal.",
        backstory=(
            "You track what is working in short-form content. You have no live trends feed, "
            "so you rely on what you know about recurring formats, seasonal moments and "
            "evergreen questions in the niche, and you never invent statistics."
        ),
        llm=llm,
        allow_delegation=False,
    )
    script_writer = Agent(
        role="Script-writer",
        goal="Turn each idea into a hook, a short script and one call to action.",
        backstory=(
            "You write reels and shorts. Your hooks earn the next three seconds, your scripts "
            "are conversational and tight, and every script ends with one clear ask."
        ),
        llm=llm,
        allow_delegation=False,
    )
    caption_writer = Agent(
        role="Caption agent",
        goal="Write a caption and relevant hashtags for each script, ready to post.",
        backstory=(
            "You write captions that add context instead of repeating the video, matched to "
            "each platform's norms, with a handful of specific hashtags rather than generic ones."
        ),
        llm=llm,
        allow_delegation=False,
    )

    ideas = Task(
        description=(
            "Creator profile:\n- Niche: {niche}\n- Goal: {goal}\n- Platforms: {platforms}\n\n"
            f"Propose exactly {DAYS_PER_PLAN} post ideas, one per day (day 1 to "
            f"{DAYS_PER_PLAN}). Vary the formats across the week. Pick each idea's platform "
            "from the creator's platforms."
        ),
        expected_output=f"{DAYS_PER_PLAN} ideas with day, title, angle and platform.",
        agent=trend_scout,
        output_pydantic=IdeaList,
    )
    scripts = Task(
        description=(
            "For every idea from the Trend-scout, write a hook, a 30-60 second script and one "
            "call to action that serves the goal: {goal}. Keep the same day numbers."
        ),
        expected_output=f"{DAYS_PER_PLAN} scripts with day, hook, script and call_to_action.",
        agent=script_writer,
        context=[ideas],
        output_pydantic=ScriptList,
    )
    captions = Task(
        description=(
            "Combine each day's idea and script into a finished post. For each day write a "
            "caption suited to its platform and 3-8 specific hashtags. Copy the idea title, "
            "platform, hook, script and call_to_action through unchanged."
        ),
        expected_output=f"{DAYS_PER_PLAN} complete posts, one per day.",
        agent=caption_writer,
        context=[ideas, scripts],
        output_pydantic=WeekPlan,
    )

    return Crew(
        agents=[trend_scout, script_writer, caption_writer],
        tasks=[ideas, scripts, captions],
        process=Process.sequential,
        task_callback=_next_step_callback(on_step),
        verbose=False,
    )


def make_plan_runner(model: str, api_key: str, max_tokens: int) -> PlanRunner:
    llm = build_llm(model, api_key, max_tokens)

    def run(plan_input: PlanInput, on_step: StepReporter = _ignore_step) -> WeekPlan:
        crew = build_plan_crew(llm, on_step)
        on_step(PLAN_STEPS[0])
        output = crew.kickoff(
            inputs={
                "niche": plan_input.niche,
                "goal": plan_input.goal,
                "platforms": ", ".join(plan_input.platforms) or "any short-form platform",
            }
        )
        plan = output.pydantic
        if not isinstance(plan, WeekPlan):
            raise ValueError("Caption agent did not return a WeekPlan")
        return plan

    return run
