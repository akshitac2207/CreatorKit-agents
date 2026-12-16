# CreatorKit agents

FastAPI service running CrewAI crews for CreatorKit, an AI content studio that turns one idea
or transcript into a week of posts, scripts, hooks, captions and a content calendar.

A background worker claims queued jobs from MongoDB (written by `POST /jobs` in
[CreatorKit-api](https://github.com/hansikhagarine31/CreatorKit-api)), runs the crew and writes
results back. The web app ([CreatorKit-web](https://github.com/hansikhagarine31/CreatorKit-web))
polls `GET /jobs/:id` on the API; this service is never called directly by the web app.

It handles two job types:

- `plan`: **Trend-scout** (7 ideas) -> **Script-writer** (hook, script, call to action) ->
  **Caption agent** (caption, hashtags).
- `repurpose`: **Repurposer** (cuts `input.count` posts, 3-10, from one transcript or blog)
  -> **Caption agent**. The source is `input.text` (pasted) or `input.source.key`, a file
  uploaded through `POST /uploads` on the API, read from S3 when `S3_BUCKET` is set and
  from `LOCAL_UPLOAD_DIR` otherwise. `.srt` and `.vtt` subtitles are reduced to their spoken
  lines; the cleaned text may be at most 50,000 characters.

While a crew runs, `progress` on the job records the current step. A finished job gets
`status: "done"` and `result.posts`, and one draft document per post is added to `posts`.
Failures set `status: "failed"` and `result.error`. Trends come from the model's knowledge,
not a live feed.

To build screens without using Gemini quota, set `USE_FAKE_CREW=true`: plan jobs then get
sample posts built from the job's niche, goal and platforms (repurpose jobs get drafts cut
from the source text) after `FAKE_CREW_DELAY_SECONDS`, and no API key is needed. `/health`
reports `"model": "fake-crew"` while it is on.

## Setup

Requires Python 3.12 or later and the same MongoDB database as the API.

```sh
python -m venv .venv
.venv/Scripts/pip install -r requirements-dev.txt   # Windows; use .venv/bin on macOS/Linux
cp .env.example .env                                # set MONGODB_URI and GEMINI_API_KEY
```

`requirements.txt` holds the runtime dependencies; `requirements-dev.txt` adds the test and
lint tools.

## Environment variables

Set in `.env` (see `.env.example`). Never commit `.env`.

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `MONGODB_URI` | yes | | MongoDB connection string, the same database as the API. |
| `GEMINI_API_KEY` | unless fake crew | | Gemini API key for the agents (https://aistudio.google.com/apikey). |
| `LLM_MODEL` | | `gemini/gemini-3.8-flash` | Model for all agents, in CrewAI's `gemini/<model-name>` form (`.env.example` sets `gemini/gemini-3.1-flash-lite`). |
| `CREW_MAX_TOKENS` | | `16000` | Max output tokens per agent step. |
| `USE_FAKE_CREW` | | `false` | `true` returns sample posts instead of calling Gemini. |
| `FAKE_CREW_DELAY_SECONDS` | | `3` | How long a fake job takes. |
| `POLL_INTERVAL_SECONDS` | | `5` | Seconds between worker polls when no job is queued. |
| `JOB_STALE_MINUTES` | | `15` | A job left `running` this long (e.g. after a crash) is picked up again. |
| `WORKER_ENABLED` | | `true` | `false` runs the HTTP service without the background worker. |
| `CREWAI_DISABLE_TELEMETRY` | | | Set to `true` to turn off CrewAI's anonymous usage telemetry. |
| `S3_BUCKET` | | (empty) | With a bucket set, uploaded sources are read from S3 (needs `s3:GetObject`). |
| `AWS_REGION` | | `us-east-1` | Region of the S3 bucket. |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | | | AWS credentials for S3, if not provided by the environment. |
| `LOCAL_UPLOAD_DIR` | | `../local-storage` | Folder for uploads when `S3_BUCKET` is empty. The default is a `local-storage` folder next to this repo's folder, where the API writes by default; set the same absolute path in both if the repos are not cloned side by side. |

## Run

```sh
.venv/Scripts/uvicorn app.main:app --port 8000      # GET http://localhost:8000/health
```

## Test and lint

```sh
.venv/Scripts/pytest                                # tests use a fake crew and mongomock
.venv/Scripts/ruff check .
```
