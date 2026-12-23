from dataclasses import replace
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.config import load_settings
from app.jobs import Runners, process_job
from app.reel import (
    DISCLAIMER,
    INLINE_LIMIT_BYTES,
    REEL_STEPS,
    TIMEOUT_MESSAGE,
    analysis_result,
    fake_reel,
    make_fake_reel_runner,
    make_reel_runner,
    reach_score,
    reel_prompt,
)
from app.schemas import AnalyzeInput, ReelAnalysis, SignalScore
from app.storage import SourceError, make_source_reader, make_video_reader


def analyze_input(**overrides) -> dict:
    data = {
        "videoId": "v1",
        "video": {
            "key": "users/u1/videos/v1.mp4",
            "contentType": "video/mp4",
            "durationSeconds": 12,
        },
        "niche": "Dance",
        "goal": "Reach new viewers",
        "caption": "Send this to your dance partner?",
    }
    data.update(overrides)
    return data


def analysis(watch=80, sends=60, likes=40) -> ReelAnalysis:
    return ReelAnalysis(
        summary="A tight dance reel.",
        hook="Opens mid-spin at 0:00.",
        signals=[
            SignalScore(signal="likes_per_reach", score=likes, reason="r1", fix="f1"),
            SignalScore(signal="Watch time", score=watch, reason="r2", fix="f2"),
            SignalScore(signal="sends-per-reach", score=sends, reason="r3", fix="f3"),
        ],
    )


def test_signals_are_normalised_and_ordered():
    names = [s.signal for s in analysis().signals]
    assert names == ["watch_time", "sends_per_reach", "likes_per_reach"]


def test_missing_signal_is_rejected():
    with pytest.raises(ValidationError, match="likes_per_reach"):
        ReelAnalysis(
            summary="s",
            hook="h",
            signals=[
                SignalScore(signal="watch_time", score=50, reason="r", fix="f"),
                SignalScore(signal="sends_per_reach", score=50, reason="r", fix="f"),
            ],
        )


def test_score_out_of_range_is_rejected():
    with pytest.raises(ValidationError):
        SignalScore(signal="watch_time", score=120, reason="r", fix="f")


def test_reach_score_is_the_weighted_average():
    # 80*0.5 + 60*0.3 + 40*0.2 = 66
    assert reach_score(analysis().signals) == 66


def test_result_carries_every_reason_and_the_disclaimer():
    result = analysis_result(analysis(), AnalyzeInput.model_validate(analyze_input()))
    assert result["videoId"] == "v1"
    assert result["reachScore"] == 66
    assert [s["label"] for s in result["signals"]] == [
        "Watch time",
        "Sends per reach",
        "Likes per reach",
    ]
    assert all(s["reason"] and s["fix"] for s in result["signals"])
    assert result["disclaimer"] == DISCLAIMER


def test_prompt_names_signals_caption_and_length():
    prompt = reel_prompt(AnalyzeInput.model_validate(analyze_input()))
    for text in ("watch_time", "sends_per_reach", "likes_per_reach", "12 seconds", "dance partner"):
        assert text in prompt
    assert "never promise views" in prompt


def test_fake_reel_uses_length_and_caption():
    short = fake_reel(AnalyzeInput.model_validate(analyze_input()))
    long_ = fake_reel(
        AnalyzeInput.model_validate(
            analyze_input(caption="", video={"key": "k", "durationSeconds": 80})
        )
    )
    assert short.signals[0].score > long_.signals[0].score
    assert short.signals[1].score > long_.signals[1].score
    assert "no model watched" in short.summary


def test_fake_runner_reports_each_step():
    seen = []
    make_fake_reel_runner(0)(AnalyzeInput.model_validate(analyze_input()), b"x", seen.append)
    assert seen == list(REEL_STEPS)


class FakeModels:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append(model)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


class FakeFiles:
    def __init__(self):
        self.deleted = []
        self.states = ["PROCESSING", "ACTIVE"]

    def upload(self, file, config):
        return SimpleNamespace(name="files/1", state=SimpleNamespace(name="PROCESSING"))

    def get(self, name):
        return SimpleNamespace(name=name, state=SimpleNamespace(name=self.states.pop(0)))

    def delete(self, name):
        self.deleted.append(name)


class Busy(Exception):
    code = 503


def test_runner_sends_video_inline_and_parses_json():
    response = SimpleNamespace(parsed=None, text=analysis().model_dump_json())
    client = SimpleNamespace(models=FakeModels([response]), files=FakeFiles())
    run = make_reel_runner("gemini/gemini-x", "key", client=client, sleep=lambda _s: None)
    seen = []
    result = run(AnalyzeInput.model_validate(analyze_input()), b"small", seen.append)
    assert reach_score(result.signals) == 66
    assert client.models.calls == ["gemini-x"]
    assert seen == list(REEL_STEPS)
    assert client.files.deleted == []


def test_runner_uploads_large_videos_and_deletes_them():
    response = SimpleNamespace(parsed=analysis(), text="")
    client = SimpleNamespace(models=FakeModels([response]), files=FakeFiles())
    run = make_reel_runner("gemini-x", "key", client=client, sleep=lambda _s: None)
    run(
        AnalyzeInput.model_validate(analyze_input()),
        b"0" * (INLINE_LIMIT_BYTES + 1),
        lambda _s: None,
    )
    assert client.files.deleted == ["files/1"]


def test_runner_falls_back_when_the_model_stays_busy():
    response = SimpleNamespace(parsed=analysis(), text="")
    client = SimpleNamespace(models=FakeModels([Busy(), Busy(), response]), files=FakeFiles())
    run = make_reel_runner(
        "gemini/main", "key", fallback_model="gemini/backup", client=client, sleep=lambda _s: None
    )
    run(AnalyzeInput.model_validate(analyze_input()), b"v", lambda _s: None)
    assert client.models.calls == ["main", "main", "backup"]


class ReadTimeout(Exception):
    pass


def test_runner_tries_once_more_when_gemini_does_not_answer():
    response = SimpleNamespace(parsed=analysis(), text="")
    client = SimpleNamespace(models=FakeModels([ReadTimeout(), response]), files=FakeFiles())
    run = make_reel_runner("gemini-x", "key", client=client, sleep=lambda _s: None)
    run(AnalyzeInput.model_validate(analyze_input()), b"v", lambda _s: None)
    assert client.models.calls == ["gemini-x"] * 2


def test_runner_switches_model_when_gemini_does_not_answer():
    response = SimpleNamespace(parsed=analysis(), text="")
    client = SimpleNamespace(models=FakeModels([ReadTimeout(), response]), files=FakeFiles())
    run = make_reel_runner(
        "gemini/main", "key", fallback_model="gemini/backup", client=client, sleep=lambda _s: None
    )
    run(AnalyzeInput.model_validate(analyze_input()), b"v", lambda _s: None)
    assert client.models.calls == ["main", "backup"]


def test_job_fails_clearly_when_gemini_never_answers(db, make_job):
    client = SimpleNamespace(models=FakeModels([ReadTimeout(), ReadTimeout()]), files=FakeFiles())
    run = make_reel_runner("gemini-x", "key", client=client, sleep=lambda _s: None)
    job = make_job(type_="analyze", status="running", input_=analyze_input())
    assert process_job(db, job, Runners(analyze=run, read_video=lambda key: b"v")) == "failed"
    error = db.jobs.find_one({"_id": job["_id"]})["result"]["error"]
    assert error == TIMEOUT_MESSAGE
    assert len(client.models.calls) == 2


def test_process_job_saves_the_reach_score(db, make_job):
    job = make_job(type_="analyze", status="running", input_=analyze_input())
    runners = Runners(analyze=make_fake_reel_runner(0), read_video=lambda key: b"video")
    assert process_job(db, job, runners) == "done"
    saved = db.jobs.find_one({"_id": job["_id"]})
    assert saved["result"]["reachScore"] > 0
    assert len(saved["result"]["signals"]) == 3
    assert saved["progress"]["completed"] == list(REEL_STEPS)


def test_process_job_fails_clearly_when_the_video_is_gone(db, make_job):
    def missing(_key):
        raise SourceError("The uploaded file was not found. Upload it again.")

    job = make_job(type_="analyze", status="running", input_=analyze_input())
    runners = Runners(analyze=make_fake_reel_runner(0), read_video=missing)
    assert process_job(db, job, runners) == "failed"
    assert "not found" in db.jobs.find_one({"_id": job["_id"]})["result"]["error"]


def test_video_reader_allows_files_over_the_source_limit(tmp_path):
    (tmp_path / "v.mp4").write_bytes(b"0" * (3 * 1024 * 1024))
    settings = replace(load_settings(), s3_bucket=None, upload_dir=str(tmp_path), max_video_mb=5)
    assert len(make_video_reader(settings)("v.mp4")) == 3 * 1024 * 1024
    with pytest.raises(SourceError, match="2 MB"):
        make_source_reader(settings)("v.mp4")
    with pytest.raises(SourceError, match="1 MB"):
        make_video_reader(replace(settings, max_video_mb=1))("v.mp4")
