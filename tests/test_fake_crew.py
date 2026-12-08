import time

from app.fake_crew import fake_week, make_fake_plan_runner
from app.schemas import DAYS_PER_PLAN, PlanInput

PROFILE = PlanInput(
    niche="Home workouts for busy parents",
    goal="Grow to 10k followers",
    platforms=["tiktok", "instagram"],
)


def test_fake_week_has_a_post_per_day_built_from_the_input():
    plan = fake_week(PROFILE)

    assert [p.day for p in plan.posts] == list(range(1, DAYS_PER_PLAN + 1))
    assert {p.platform for p in plan.posts} == {"tiktok", "instagram"}
    assert "Home workouts for busy parents" in plan.posts[0].idea
    assert "Grow to 10k followers" in plan.posts[-1].script
    for post in plan.posts:
        assert post.hook and post.script and post.call_to_action and post.caption
        assert post.hashtags and all(tag.startswith("#") for tag in post.hashtags)


def test_fake_week_works_without_platforms():
    plan = fake_week(PlanInput(niche="Cooking", goal="Post daily"))
    assert {p.platform for p in plan.posts} == {"tiktok"}


def test_fake_runner_waits_then_returns_a_week():
    run = make_fake_plan_runner(delay_seconds=0.2)

    started = time.monotonic()
    plan = run(PROFILE)

    assert time.monotonic() - started >= 0.2
    assert len(plan.posts) == DAYS_PER_PLAN


def test_fake_runner_reports_each_step():
    steps = []
    make_fake_plan_runner(delay_seconds=0)(PROFILE, steps.append)
    assert steps == ["trend-scout", "script-writer", "caption"]
