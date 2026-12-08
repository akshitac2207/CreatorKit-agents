# CreatorKit agents

FastAPI service running CrewAI crews. A background worker claims queued jobs from MongoDB
(written by `POST /jobs` in `../api`), runs the crew and writes results back. The UI polls
`GET /jobs/:id` on the API; this service is never called directly by the web app.

Today it handles `plan` jobs with three agents in sequence: **Trend-scout** (7 ideas) ->
**Script-writer** (hook, script, call to action) -> **Caption agent** (caption, hashtags).
A finished job gets `status: "done"` and `result.posts`, and 7 draft documents are added to
`posts`. Failures set `status: "failed"` and `result.error`. Trends come from the model's
knowledge, not a live feed. The agents use Gemini; set the model with
`LLM_MODEL` (CrewAI's `gemini/<model-name>` form, default `gemini/gemini-3.8-flash`).

To build screens without using Gemini quota, set `USE_FAKE_CREW=true`: plan jobs then get
sample posts built from the job's niche, goal and platforms after `FAKE_CREW_DELAY_SECONDS`
(default 3), and no API key is needed. `/health` reports `"model": "fake-crew"` while it is on.

```sh
python -m venv .venv
.venv/Scripts/pip install -r requirements-dev.txt   # Windows; use .venv/bin on macOS/Linux
cp .env.example .env                                # set MONGODB_URI and GEMINI_API_KEY
.venv/Scripts/uvicorn app.main:app --port 8000      # GET /health
.venv/Scripts/pytest                                # tests use a fake crew and mongomock
.venv/Scripts/ruff check .
```
