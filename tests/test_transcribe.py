from datetime import timedelta
from types import SimpleNamespace

import pytest
from bson import ObjectId
from google.genai import errors

from app.fake_crew import make_fake_transcribe_runner
from app.jobs import Runners, process_next_job
from app.resilience import BUSY_MESSAGE, RETRY_DELAYS
from app.schemas import TranscribeInput
from app.storage import make_local_deleter, make_local_reader
from app.transcribe import (
    STYLE_INSTRUCTIONS,
    make_transcribe_runner,
    own_voice_key,
    transcribe_instruction,
)

STALE = timedelta(minutes=15)
AUDIO = b"RIFF....WAVEfmt fake audio bytes"


class FakeGemini:
    """Stands in for google.genai.Client: records calls, fails as told, returns text."""

    def __init__(self, text="Namaste dosto", fail_models=(), failures=0):
        self.text = text
        self.calls = []
        self.fail_models = set(fail_models)
        self.failures = failures  # fail this many calls on the first model, then work
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config):
        self.calls.append(SimpleNamespace(model=model, contents=contents, config=config))
        if model in self.fail_models or self.failures > 0:
            self.failures -= 1
            raise errors.ServerError(503, {"error": {"message": "The model is overloaded"}})
        return SimpleNamespace(text=self.text)


def run_transcribe(client, style="roman", fallback=None, waits=None):
    runner = make_transcribe_runner(
        "gemini/gemini-3.8-flash",
        "test-key",
        fallback,
        client=client,
        sleep=(waits if waits is not None else []).append,
    )
    return runner(TranscribeInput(audioKey="k", style=style), AUDIO, "audio/wav", lambda _s: None)


def test_instruction_follows_the_style():
    roman = transcribe_instruction("roman")
    assert "exactly what is said" in roman
    assert "no summary and no commentary" in roman
    assert "Roman letters" in roman and "Instagram" in roman and "English words as spoken" in roman
    assert "native script" in transcribe_instruction("native")
    english = transcribe_instruction("english")
    assert "Translate nothing" in english and "English only" in english
    assert set(STYLE_INSTRUCTIONS) == {"roman", "native", "english"}


def test_runner_sends_the_audio_and_the_style_instruction_to_the_model():
    client = FakeGemini(text="  Namaste dosto  ")

    text = run_transcribe(client, style="native")

    call = client.calls[0]
    assert text.strip() == "Namaste dosto"
    assert call.model == "gemini-3.8-flash"  # CrewAI's "gemini/" prefix is dropped
    audio_part = call.contents[0]
    assert audio_part.inline_data.data == AUDIO
    assert audio_part.inline_data.mime_type == "audio/wav"
    assert call.config.system_instruction == transcribe_instruction("native")
    assert call.config.temperature == 0.0


def test_a_503_is_retried_with_growing_delays():
    client = FakeGemini(failures=2)
    waits = []

    assert run_transcribe(client, waits=waits) == "Namaste dosto"

    assert len(client.calls) == 3
    assert waits == [RETRY_DELAYS[0], RETRY_DELAYS[1]]


def test_the_fallback_model_runs_once_after_the_retries_fail():
    client = FakeGemini(fail_models={"gemini-3.8-flash"})

    text = run_transcribe(client, fallback="gemini/gemini-3.1-flash-lite")

    assert text == "Namaste dosto"
    assert [c.model for c in client.calls] == ["gemini-3.8-flash"] * 4 + ["gemini-3.1-flash-lite"]


def test_without_a_fallback_the_busy_error_is_raised_after_three_retries():
    client = FakeGemini(failures=99)

    with pytest.raises(errors.ServerError):
        run_transcribe(client)

    assert len(client.calls) == 4


def test_fake_runner_returns_sample_text_per_style():
    run = make_fake_transcribe_runner(0)
    steps = []

    texts = {
        style: run(TranscribeInput(audioKey="k", style=style), b"", "audio/wav", steps.append)
        for style in ("roman", "native", "english")
    }

    assert texts["roman"].startswith("Namaste")
    assert "नमस्ते" in texts["native"]
    assert texts["english"].startswith("Hi everyone")
    assert steps == ["transcribe"] * 3


# --- the job ---


@pytest.fixture
def storage(tmp_path):
    return SimpleNamespace(
        dir=tmp_path,
        read=make_local_reader(str(tmp_path)),
        delete=make_local_deleter(str(tmp_path)),
    )


def make_audio(storage, user_id, ext="wav"):
    key = f"uploads/{user_id}/voice/{ObjectId()}.{ext}"
    path = storage.dir / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(AUDIO)
    return key, path


def runners_for(storage, client, **kwargs):
    runner = make_transcribe_runner(
        "gemini/gemini-3.8-flash", "k", client=client, sleep=lambda s: 0
    )
    return Runners(
        transcribe=runner, read_source=storage.read, delete_source=storage.delete, **kwargs
    )


def test_transcribe_job_stores_the_text_and_deletes_the_audio(db, make_job, storage):
    user = ObjectId()
    key, path = make_audio(storage, user)
    job = make_job(type_="transcribe", input_={"audioKey": key, "style": "roman"})
    db.jobs.update_one({"_id": job["_id"]}, {"$set": {"userId": user}})
    client = FakeGemini(text="Aaj ka tip simple hai")

    status = process_next_job(db, runners_for(storage, client), STALE)

    stored = db.jobs.find_one({"_id": job["_id"]})
    assert status == "done"
    assert stored["result"] == {"text": "Aaj ka tip simple hai"}
    assert stored["progress"]["completed"] == ["transcribe"]
    assert client.calls[0].contents[0].inline_data.data == AUDIO
    assert not path.exists()


def test_the_audio_is_deleted_when_the_model_keeps_failing(db, make_job, storage):
    user = ObjectId()
    key, path = make_audio(storage, user)
    job = make_job(type_="transcribe", input_={"audioKey": key, "style": "english"})
    db.jobs.update_one({"_id": job["_id"]}, {"$set": {"userId": user}})

    status = process_next_job(db, runners_for(storage, FakeGemini(failures=99)), STALE)

    assert status == "failed"
    assert db.jobs.find_one({"_id": job["_id"]})["result"] == {"error": BUSY_MESSAGE}
    assert not path.exists()


def test_another_users_audio_key_is_refused_and_left_alone(db, make_job, storage):
    key, path = make_audio(storage, ObjectId())  # belongs to someone else
    job = make_job(type_="transcribe", input_={"audioKey": key, "style": "roman"})
    client = FakeGemini()

    status = process_next_job(db, runners_for(storage, client), STALE)

    assert status == "failed"
    assert db.jobs.find_one({"_id": job["_id"]})["result"] == {"error": "Invalid audio key."}
    assert client.calls == []
    assert path.exists()


def test_a_missing_clip_fails_with_a_readable_error(db, make_job, storage):
    user = ObjectId()
    missing = f"uploads/{user}/voice/{ObjectId()}.wav"
    job = make_job(type_="transcribe", input_={"audioKey": missing, "style": "roman"})
    db.jobs.update_one({"_id": job["_id"]}, {"$set": {"userId": user}})

    status = process_next_job(db, runners_for(storage, FakeGemini()), STALE)

    assert status == "failed"
    assert "not found" in db.jobs.find_one({"_id": job["_id"]})["result"]["error"]


@pytest.mark.parametrize("reply", ["", "   \n", None])
def test_no_speech_gives_an_empty_text_not_a_failure(db, make_job, storage, reply):
    user = ObjectId()
    key, path = make_audio(storage, user)
    job = make_job(type_="transcribe", input_={"audioKey": key, "style": "roman"})
    db.jobs.update_one({"_id": job["_id"]}, {"$set": {"userId": user}})

    status = process_next_job(db, runners_for(storage, FakeGemini(text=reply)), STALE)

    stored = db.jobs.find_one({"_id": job["_id"]})
    assert status == "done"
    assert stored["result"] == {"text": ""}
    assert not path.exists()  # the clip is still deleted


def test_the_instruction_tells_the_model_to_return_nothing_rather_than_invent():
    for style in ("roman", "native", "english"):
        instruction = transcribe_instruction(style)
        assert "If no speech is audible, or you cannot understand it, return an empty string." in (
            instruction
        )
        assert "Never invent or complete sentences." in instruction


def test_own_voice_key_checks_shape_and_owner():
    user = ObjectId()
    good = f"uploads/{user}/voice/{ObjectId()}.webm"

    assert own_voice_key(good, user)
    assert not own_voice_key(good, ObjectId())
    assert not own_voice_key(f"uploads/{user}/voice/../x.webm", user)
    assert not own_voice_key(f"uploads/{user}/videos/{ObjectId()}.webm", user)
    assert not own_voice_key(f"uploads/{user}/voice/{ObjectId()}.exe", user)
