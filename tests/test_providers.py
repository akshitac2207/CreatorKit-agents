import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest
from google.genai import errors

from app.config import load_settings
from app.crew import FreeModels, build_llm
from app.providers import NEXT_MINUTE, HostedModel, groq, openrouter
from app.resilience import FallbackUnavailable, call_with_retries, make_resilient
from app.schemas import IdeaList

IDEAS = {"ideas": [{"day": 1, "title": "t", "angle": "a", "platform": "instagram"}]}


def busy():
    return errors.ServerError(503, {"error": {"message": "overloaded"}})


@pytest.fixture
def groq_server():
    """A local stand-in for Groq's API; `replies` holds the status codes to answer with."""
    seen, replies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append({"path": self.path, "auth": self.headers["Authorization"], **body})
            status = replies.pop(0) if replies else 200
            answer = {
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": server.content},
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
            data = json.dumps(
                answer
                if status == 200
                else {
                    "error": {
                        "message": "no",
                        "code": "json_validate_failed" if status == 400 else "",
                    }
                }
            ).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.seen, server.replies, server.content = seen, replies, json.dumps(IDEAS)
    server.url = f"http://127.0.0.1:{server.server_port}/openai/v1"
    yield server
    server.shutdown()
    server.server_close()


def backup(server, waits=None, **options):
    sleep = (waits if waits is not None else []).append
    return groq(
        "openai/gpt-oss-120b",
        "groq-key",
        16000,
        8000,
        base_url=server.url,
        retry_delays=NEXT_MINUTE,
        sleep=sleep,
        **options,
    )


def test_the_request_fits_the_per_minute_limit_and_asks_for_the_schema(groq_server):
    prompt = "Plan my week. " * 300

    result = backup(groq_server, temperature=1.2).call(
        [{"role": "user", "content": prompt}], response_model=IdeaList
    )

    [sent] = groq_server.seen
    assert sent["path"] == "/openai/v1/chat/completions"
    assert sent["auth"] == "Bearer groq-key"
    assert sent["model"] == "openai/gpt-oss-120b"
    assert sent["reasoning_effort"] == "low"
    assert sent["temperature"] == 1.2
    assert 2500 <= sent["max_completion_tokens"] <= 8000 - len(prompt) / 4
    schema = sent["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert schema["schema"]["additionalProperties"] is False
    assert "Plan my week" in json.dumps(sent["messages"])
    parsed = result if isinstance(result, IdeaList) else IdeaList.model_validate_json(result)
    assert parsed.ideas[0].title == "t"


def test_a_request_too_long_for_groq_is_not_sent(groq_server):
    with pytest.raises(FallbackUnavailable, match="too long"):
        backup(groq_server).call([{"role": "user", "content": "word " * 6000}])
    assert groq_server.seen == []


def test_hindi_counts_as_more_tokens_than_english():
    model = groq("m", "k", 16000, 8000)
    assert model.reply_tokens("नमस्ते दोस्तों " * 50) < model.reply_tokens("hello my friends " * 50)


def test_groq_waits_for_the_next_minute_when_it_is_over_its_limit(groq_server):
    waits = []
    groq_server.replies.extend([429] * 3)  # CrewAI's own quick tries

    backup(groq_server, waits).call("hi", response_model=IdeaList)

    assert waits == [60.0]
    assert len(groq_server.seen) == 4


def test_groq_is_asked_again_when_its_json_breaks_the_schema(groq_server):
    waits = []
    groq_server.replies.append(400)

    result = backup(groq_server, waits).call("hi", response_model=IdeaList)

    assert result
    assert (len(groq_server.seen), waits) == (2, [])


def test_groq_gives_up_after_three_broken_answers(groq_server):
    groq_server.replies.extend([400] * 5)
    with pytest.raises(FallbackUnavailable):
        backup(groq_server).call("hi", response_model=IdeaList)
    assert len(groq_server.seen) == 3


def test_a_groq_error_shows_the_original_gemini_error(groq_server):
    groq_server.replies.append(401)
    main = type("Main", (), {"call": lambda self, *a, **k: (_ for _ in ()).throw(busy())})()

    llm = make_resilient(main, backup(groq_server), delays=(), sleep=lambda _s: None)

    with pytest.raises(errors.ServerError):
        llm.call("hi")


def test_a_timeout_goes_straight_to_the_fallback_only_when_asked():
    def never_answers():
        raise httpx.ReadTimeout("no answer")

    waits = []
    answer = call_with_retries(
        never_answers, lambda: "groq", sleep=waits.append, switch_on_timeout=True
    )
    assert (answer, waits) == ("groq", [])
    with pytest.raises(httpx.ReadTimeout):
        call_with_retries(never_answers, lambda: "groq", sleep=waits.append)


def test_openrouter_sends_the_model_list_and_needs_the_schema(groq_server):
    model = openrouter(("a:free", "b:free"), "or-key", 16000, 1.2, base_url=groq_server.url)

    assert model.call("word " * 20000, response_model=IdeaList)  # far too long for Groq

    [sent] = groq_server.seen
    assert sent["auth"] == "Bearer or-key"
    assert sent["models"] == ["a:free", "b:free"]
    assert sent["provider"] == {"require_parameters": True}
    assert sent["max_completion_tokens"] == 16000
    assert sent["response_format"]["json_schema"]["schema"]


@pytest.mark.parametrize("answer", ["not json", '{"ideas": [{"day": 1}]}', ""])
def test_an_answer_that_breaks_the_schema_is_never_passed_on(groq_server, answer):
    groq_server.content = answer
    model = openrouter(("a:free",), "k", 16000, base_url=groq_server.url)
    with pytest.raises(FallbackUnavailable):
        model.call("hi", response_model=IdeaList)


@pytest.fixture
def tried(monkeypatch):
    """Stands in for every model: records who was asked, and fails those in `tried.down`."""
    from crewai.llms.providers.gemini.completion import GeminiCompletion

    class Tried(list):
        down = set()

    order = Tried()

    def ask(self, *_args, **_kwargs):
        name = getattr(self, "name", None) or self.model
        order.append(name)
        if name in order.down:
            raise FallbackUnavailable(name) if name in ("Groq", "OpenRouter") else busy()
        return f"from {name}"

    monkeypatch.setattr(HostedModel, "call", ask)
    monkeypatch.setattr(GeminiCompletion, "call", ask)
    monkeypatch.setattr("app.resilience.make_resilient.__defaults__", (None, (), lambda _s: 0))
    return order


ALL = ["Groq", "OpenRouter", "gemini-main", "gemini-lite", "Groq"]


@pytest.mark.parametrize("working", [0, 1, 2, 3])
def test_each_model_takes_over_when_the_ones_before_it_fail(tried, working):
    tried.down = set(ALL[:working])
    free = FreeModels(groq_api_key="g", openrouter_api_key="o")
    llm = build_llm("gemini/gemini-main", "k", 100, fallback_model="gemini/gemini-lite", free=free)

    assert llm.call("hi") == f"from {ALL[working]}"
    assert tried == ALL[: working + 1]


def test_when_every_model_fails_the_job_sees_the_busy_error(tried):
    tried.down = set(ALL)
    free = FreeModels(groq_api_key="g", openrouter_api_key="o")
    llm = build_llm("gemini/gemini-main", "k", 100, fallback_model="gemini/gemini-lite", free=free)

    with pytest.raises(errors.ServerError):
        llm.call("hi")
    assert tried == ALL


def test_models_without_a_key_are_skipped(tried):
    assert build_llm("gemini/gemini-main", "k", 100).call("hi") == "from gemini-main"
    only_openrouter = FreeModels(openrouter_api_key="o")
    assert (
        build_llm("gemini/gemini-main", "k", 100, free=only_openrouter).call("hi")
        == "from OpenRouter"
    )


def test_only_the_last_groq_try_waits(groq_server):
    free = FreeModels(groq_api_key="g")
    first = free.in_order(16000, None)[0]
    assert first._retry_delays == ()
    assert free.groq(16000, None, retry_delays=NEXT_MINUTE)._retry_delays == (60.0,)


def test_free_model_settings(monkeypatch):
    names = ("GROQ_API_KEY", "GROQ_MODEL", "OPENROUTER_API_KEY", "OPENROUTER_MODELS")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    settings = load_settings()
    assert (settings.groq_api_key, settings.openrouter_api_key) == (None, None)
    assert settings.groq_model == "openai/gpt-oss-120b"
    assert all(name.endswith(":free") for name in settings.openrouter_models)
    monkeypatch.setenv("OPENROUTER_MODELS", "a:free, b:free")
    assert load_settings().openrouter_models == ("a:free", "b:free")
