from datetime import UTC, datetime, timedelta

import pytest
from bson import ObjectId
from pydantic import ValidationError

import app.main as main
from app.config import load_settings
from app.crew import build_llm, build_review_crew
from app.fake_crew import fake_review, make_fake_review_runner
from app.jobs import Runners, process_job
from app.review import (
    NEEDS_LOGS_MESSAGE,
    ReviewCheckFailed,
    check_review,
    has_logs,
    post_stats,
    review_brief,
)
from app.schemas import ReviewInput, Suggestion, WeeklyReview

NOW = datetime(2027, 1, 10, 12, tzinfo=UTC)
IDS = [str(ObjectId()) for _ in range(3)]


def iso(days_ago: float) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat()


def log(views, likes, comments, days_ago, notes=None):
    return {
        "views": views,
        "likes": likes,
        "comments": comments,
        "notes": notes,
        "loggedAt": iso(days_ago),
    }


def review_input(voice=None, logs=True) -> dict:
    data = {
        "window": {"from": iso(7), "to": iso(0)},
        "niche": "Home fitness",
        "goal": "Grow to 10k",
        "platforms": ["tiktok"],
        "posts": [
            {
                "postId": IDS[0],
                "idea": "Warm-up myths",
                "hook": "Stop stretching like this",
                "status": "published",
                "logs": [log(300, 20, 2, 4), log(1200, 85, 9, 1, "Picked up by explore")]
                if logs
                else [],
            },
            {
                "postId": IDS[1],
                "idea": "Five-minute starter",
                "hook": "No time? Try this",
                "status": "published",
                "logs": [log(150, 4, 0, 2)] if logs else [],
            },
            {
                "postId": IDS[2],
                "idea": "Desk stretches",
                "status": "scheduled",
                "scheduledAt": iso(1),
                "logs": [],
            },
        ],
    }
    if voice:
        data["voice"] = voice
    return data


def parsed(**kwargs) -> ReviewInput:
    return ReviewInput.model_validate(review_input(**kwargs))


def suggestion(post_ids, evidence="1,200 views", title="Do this"):
    return Suggestion(title=title, detail="Because.", post_ids=post_ids, evidence=evidence)


def review(suggestions) -> WeeklyReview:
    return WeeklyReview(
        summary="Good week.",
        what_worked=["Warm-up myths: 1,200 views"],
        what_to_change=["Five-minute starter: 150 views"],
        suggestions=suggestions,
    )


# --- stats, brief and schema


def test_post_stats_use_the_latest_log():
    stats = post_stats(parsed().posts[0])
    assert (stats.views, stats.likes, stats.comments, stats.logs) == (1200, 85, 9, 2)
    assert stats.first_views == 300
    assert stats.engagement == 7.8
    assert stats.engagement_text == "7.8%"
    assert post_stats(parsed().posts[2]) is None


def test_engagement_is_none_without_views():
    data = review_input()
    data["posts"][0]["logs"] = [log(0, 0, 0, 1)]
    stats = post_stats(ReviewInput.model_validate(data).posts[0])
    assert stats.engagement is None
    assert stats.engagement_text == "n/a"


def test_brief_lists_every_post_with_its_logged_numbers():
    brief = review_brief(parsed())
    assert 'P1: "Warm-up myths" (status: published)' in brief
    assert "300 views, 20 likes, 2 comments" in brief
    assert "1,200 views, 85 likes, 9 comments | note: Picked up by explore" in brief
    assert "engagement 7.8%" in brief
    assert 'P3: "Desk stretches"' in brief
    assert "No results logged this week." in brief


def test_has_logs():
    assert has_logs(parsed())
    assert not has_logs(parsed(logs=False))


def test_review_needs_three_to_five_suggestions():
    with pytest.raises(ValidationError):
        review([suggestion(["P1"]), suggestion(["P2"])])
    six = review([suggestion(["P1"], title=f"S{i}") for i in range(6)])
    assert [s.title for s in six.suggestions] == ["S0", "S1", "S2", "S3", "S4"]
    with pytest.raises(ValidationError):
        WeeklyReview(
            summary="x",
            what_worked=["  "],
            what_to_change=["y"],
            suggestions=[suggestion(["P1"])] * 3,
        )


# --- tying suggestions to posts and numbers


def test_check_maps_labels_to_post_ids_and_drops_untied_suggestions():
    checked = check_review(
        review(
            [
                suggestion(["P1", "p1", IDS[1]]),
                suggestion(["P9"]),  # no such post
                suggestion(["P2"], evidence="a lot of views"),  # no numbers
                suggestion(["P2", "nope"], evidence="150 views"),
                suggestion(["P3"], evidence="0 results logged"),
            ]
        ),
        parsed(),
    )
    assert [s.post_ids for s in checked.suggestions] == [[IDS[0], IDS[1]], [IDS[1]], [IDS[2]]]


def test_check_fails_when_fewer_than_three_are_tied():
    with pytest.raises(ReviewCheckFailed):
        check_review(
            review([suggestion(["P1"]), suggestion(["P7"]), suggestion(["P2"], evidence="lots")]),
            parsed(),
        )


# --- the Reviewer task


def test_review_task_reads_the_posts_and_voice():
    crew = build_review_crew(build_llm("gemini/gemini-test", "key", 1000))
    [task] = crew.tasks
    assert [a.role for a in crew.agents] == ["Reviewer"]
    assert task.output_pydantic is WeeklyReview
    for placeholder in ("{posts}", "{voice}", "{window}", "{niche}", "{goal}", "{platforms}"):
        assert placeholder in task.description
    assert "Never invent" in task.description
    assert "3 to 5" in task.description


def test_main_wires_review_runners(monkeypatch):
    monkeypatch.setenv("USE_FAKE_CREW", "true")
    assert main.build_runners(load_settings()).review is not None
    monkeypatch.setenv("USE_FAKE_CREW", "false")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("S3_BUCKET", raising=False)
    assert "review" in main.build_runners(load_settings()).types


# --- the fake Reviewer


def test_fake_review_uses_the_logged_numbers():
    result = check_review(fake_review(parsed()), parsed())
    text = " ".join(
        [result.summary, *result.what_worked, *result.what_to_change]
        + [f"{s.title} {s.detail} {s.evidence}" for s in result.suggestions]
    )
    assert result.summary.startswith("You logged 3 results across 2 posts")
    assert "1,350 views, 89 likes and 9 comments" in result.summary
    assert (
        '"Warm-up myths" did best, with 7.8% engagement (1,200 views, 85 likes, 9 comments)' in text
    )
    assert "from 300 to 1,200 views" in text
    assert '"Five-minute starter" reached only 150 views' in text
    assert '"Desk stretches"' in text
    assert 3 <= len(result.suggestions) <= 5
    assert result.suggestions[0].post_ids == [IDS[0]]
    assert result.suggestions[0].evidence == "7.8% engagement on 1,200 views"
    assert result.suggestions[1].post_ids == [IDS[1]]
    assert result.suggestions[1].evidence == "150 views, 4 likes, 0 comments"
    assert result.suggestions[-1].post_ids == [IDS[2]]


def test_fake_review_with_one_logged_post_still_gives_three():
    data = review_input()
    data["posts"] = data["posts"][:1]
    single = ReviewInput.model_validate(data)
    result = check_review(fake_review(single), single)
    assert len(result.suggestions) == 3
    assert all(s.post_ids == [IDS[0]] for s in result.suggestions)


def test_fake_review_follows_the_voice():
    voice = {"tone": "Warm", "samplePhrases": ["Real talk:"], "wordsToAvoid": ["engagement"]}
    result = fake_review(parsed(voice=voice))
    assert result.summary.startswith("Real talk: You logged")
    every = [result.summary, *result.what_worked, *result.what_to_change] + [
        f"{s.title} {s.detail} {s.evidence}" for s in result.suggestions
    ]
    assert not any("engagement" in t.lower() for t in every)


# --- review jobs


def test_job_without_logs_asks_for_results_and_skips_the_reviewer(db, make_job):
    calls = []
    job = make_job(type_="review", status="running", input_=review_input(logs=False))

    status = process_job(db, job, Runners(review=lambda *args: calls.append(args)))

    stored = db.jobs.find_one({"_id": job["_id"]})
    assert status == "done"
    assert calls == []
    assert stored["result"] == {
        "needsLogs": True,
        "message": NEEDS_LOGS_MESSAGE,
        "window": review_input()["window"],
    }
    assert "log some results first" in NEEDS_LOGS_MESSAGE.lower()


def test_job_with_logs_stores_the_review_and_post_stats(db, make_job):
    steps = []
    runner = make_fake_review_runner(0)
    job = make_job(type_="review", status="running", input_=review_input())

    def run(review_in, on_step):
        steps.append("called")
        return runner(review_in, on_step)

    status = process_job(db, job, Runners(review=run))

    stored = db.jobs.find_one({"_id": job["_id"]})
    result = stored["result"]
    assert status == "done"
    assert steps == ["called"]
    assert stored["progress"] == {"step": None, "completed": ["reviewer"]}
    assert result["needsLogs"] is False
    assert result["window"] == review_input()["window"]
    assert result["review"]["summary"].startswith("You logged 3 results")
    first = result["review"]["suggestions"][0]
    assert first["posts"] == [{"postId": IDS[0], "idea": "Warm-up myths"}]
    assert first["evidence"] == "7.8% engagement on 1,200 views"
    assert result["posts"] == [
        {
            "postId": IDS[0],
            "idea": "Warm-up myths",
            "logs": 2,
            "latest": {"views": 1200, "likes": 85, "comments": 9},
            "engagement": 7.8,
        },
        {
            "postId": IDS[1],
            "idea": "Five-minute starter",
            "logs": 1,
            "latest": {"views": 150, "likes": 4, "comments": 0},
            "engagement": 2.7,
        },
        {"postId": IDS[2], "idea": "Desk stretches", "logs": 0, "latest": None, "engagement": None},
    ]
    assert db.posts.count_documents({}) == 0


def test_job_fails_when_the_reviewer_does_not_tie_suggestions_to_posts(db, make_job):
    job = make_job(type_="review", status="running", input_=review_input())
    untied = review([suggestion(["P8"]), suggestion(["P9"]), suggestion(["P1"], evidence="many")])

    status = process_job(db, job, Runners(review=lambda review_in, on_step: untied))

    stored = db.jobs.find_one({"_id": job["_id"]})
    assert status == "failed"
    assert "didn't tie its suggestions" in stored["result"]["error"]


def test_invalid_review_input_fails_the_job(db, make_job):
    job = make_job(type_="review", status="running", input_={"posts": []})
    assert process_job(db, job, Runners(review=lambda *a: None)) == "failed"
    assert "Invalid job input" in db.jobs.find_one({"_id": job["_id"]})["result"]["error"]
