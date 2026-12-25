# CreatorKit agents

FastAPI service running CrewAI crews for CreatorKit, an AI content studio that turns one idea
or transcript into a week of posts, scripts, hooks, captions and a content calendar.

A background worker claims queued jobs from MongoDB (written by `POST /jobs` in
[CreatorKit-api](https://github.com/hansikhagarine31/CreatorKit-api)), runs the crew and writes
results back. The web app ([CreatorKit-web](https://github.com/hansikhagarine31/CreatorKit-web))
polls `GET /jobs/:id` on the API; this service is never called directly by the web app.

It handles these job types:

- `plan`: **Trend-scout** (7 ideas) -> **Script-writer** (hook, script, call to action) ->
  **Caption agent** (caption, hashtags).
- `repurpose`: **Repurposer** (cuts `input.count` posts, 3-10, from one transcript or blog)
  -> **Caption agent**. The source is `input.text` (pasted) or `input.source.key`, a file
  uploaded through `POST /uploads` on the API, read from S3 when `S3_BUCKET` is set and
  from `LOCAL_UPLOAD_DIR` otherwise. `.srt` and `.vtt` subtitles are reduced to their spoken
  lines; the cleaned text may be at most 50,000 characters. The Repurposer uses only facts
  that are in the source. Each post in `result.posts` has a `sourceQuote` (at most 25 words,
  copied from the source; a check sends the Repurposer back once if a quote is not in the
  source, and drops posts whose quote still isn't). If the source is too thin for `count`
  posts, fewer come back and `result.note` says why.
- `transcribe`: `POST /voice/transcribe` in the API stores a clip (up to 5 MB) and queues
  `{ audioKey, style }`. The clip is sent to Gemini with the instruction to transcribe exactly
  what is said and add nothing: `roman` writes Hindi and Telugu in Roman letters as creators
  type them on Instagram and keeps English words as spoken, `native` uses the native script,
  `english` translates nothing and writes English only. The result is `{ text }`; with no
  audible or understandable speech the text is an empty string, not a failure. Only the job
  owner's own `uploads/<userId>/voice/` files are read, and the clip is deleted when the job
  ends, done or failed. It uses the same retry and fallback model as the crews, and no extra
  package (the Gemini client comes with CrewAI).

When the creator's brand voice has a `contentStyle` of `hinglish`, `tenglish`, `hindi_script`
or `telugu_script`, the plan and repurpose prompts tell the agents to write in that style, with
two example lines, hashtags in English, and names and brand terms unchanged. `english` (the
default) adds nothing, and the weekly review stays in English.

While a crew runs, `progress` on the job records the current step. A finished job gets
`status: "done"` and `result.posts`, and one draft document per post is added to `posts`.
Failures set `status: "failed"` and `result.error`. Trends come from the model's knowledge,
not a live feed.

To build screens without using Gemini quota, set `USE_FAKE_CREW=true`: plan jobs then get
sample posts built from the job's niche, goal and platforms (repurpose jobs get drafts cut
from the source text, transcribe jobs a short sample transcript) after `FAKE_CREW_DELAY_SECONDS`, and no API key is needed. `/health`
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
| `LLM_FALLBACK_MODEL` | | (empty) | Optional second model, same form as `LLM_MODEL`. Used once for a call that still fails with 429 or 503 after 3 retries. |
| `GROQ_API_KEY` | | (empty) | Optional. Groq then writes first, see [Which model writes](#which-model-writes). Key: https://console.groq.com/keys. |
| `GROQ_MODEL` | | `openai/gpt-oss-120b` | Groq model. It must support strict structured outputs. |
| `GROQ_TOKENS_PER_MINUTE` | | `8000` | Your Groq plan's tokens per minute for that model; requests are sized to fit it. |
| `OPENROUTER_API_KEY` | | (empty) | Optional. OpenRouter then writes when Groq can't. Key: https://openrouter.ai/keys. |
| `OPENROUTER_MODELS` | | `z-ai/glm-5.3:free,nvidia/nemotron-3.5-super-vl:free` | Tried in order, comma-separated. Ids ending in `:free` cost nothing; each must support structured outputs. |
| `CREW_MAX_TOKENS` | | `16000` | Max output tokens per agent step. |
| `USE_FAKE_CREW` | | `false` | `true` returns sample posts instead of calling Gemini. |
| `FAKE_CREW_DELAY_SECONDS` | | `3` | How long a fake job takes. |
| `REDIS_URL` | | (empty) | Optional Redis, e.g. `redis://localhost:6379`; use the same value as the API. Jobs are then picked up from `jobs:<type>` as soon as the API pushes them. See [Redis](#redis-optional). |
| `AGENT_CONCURRENCY` | | `2` | Most jobs run at the same time. Each running job uses Gemini quota. |
| `POLL_INTERVAL_SECONDS` | | `5` | Seconds between worker polls when no job is queued (and the longest the worker waits on Redis before polling). |
| `STALE_JOB_MINUTES` | | `15` | A job left `running` this long without progress (e.g. after a crash) is picked up again. The clock restarts each time a step starts, so it must exceed your slowest single step, including model retries and the fallback call. Old name `JOB_STALE_MINUTES` still works. |
| `WORKER_ENABLED` | | `true` | `false` runs the HTTP service without the background worker. |
| `CREWAI_DISABLE_TELEMETRY` | | | Set to `true` to turn off CrewAI's anonymous usage telemetry. |
| `S3_BUCKET` | | (empty) | With a bucket set, uploaded sources are read from S3 (needs `s3:GetObject`). |
| `AWS_REGION` | | `us-east-1` | Region of the S3 bucket. |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | | | AWS credentials for S3, if not provided by the environment. |
| `LOCAL_UPLOAD_DIR` | | `../local-storage` | Folder for uploads when `S3_BUCKET` is empty. The default is a `local-storage` folder next to this repo's folder, where the API writes by default; set the same absolute path in both if the repos are not cloned side by side. |

## Reel analysis and Reach Score (step 7)

`analyze` jobs score one uploaded video. Gemini watches it (inline up to 18 MB, through the
Gemini Files API above that, deleted afterwards) and scores watch time, sends per reach and
likes per reach from 0 to 100, each with the reason behind it (with timestamps) and one fix.
The Reach Score is their weighted average, worked out in code: watch time 50%, sends 30%,
likes 20%. It uses the `google-genai` client that `crewai[google-genai]` already installs.
Videos are read from S3 or `LOCAL_UPLOAD_DIR` up to `MAX_VIDEO_MB` (default 100, keep it the
same as in api/). Each request to Gemini is given 75 seconds. Set `LLM_FALLBACK_MODEL` (for example
`gemini/gemini-3.5-flash-lite`): when the main model is busy or doesn't answer, the analysis
switches to it after one retry. With `USE_FAKE_CREW` on, scores come from the video's length and caption only
and say so.

## Redis (optional)

Redis only makes pickup faster. [CreatorKit-api](https://github.com/hansikhagarine31/CreatorKit-api)
saves each job in MongoDB, then `LPUSH`es its id onto `jobs:plan`, `jobs:repurpose`, `jobs:transcribe` or
`jobs:review`. With `REDIS_URL` set (the same value in both `.env` files), this service blocks
on those lists with `BRPOP`, loads the job from MongoDB and runs it. MongoDB stays the source of
truth, so nothing depends on Redis being up:

- **Claiming.** A job is claimed with one update (`status: queued` to `running`). If the job is
  missing, not queued any more, or another worker or thread took it first, the message is
  skipped, so a job never runs twice, even with duplicate messages or several workers.
- **Fallback.** With `REDIS_URL` unset, or Redis unreachable, the worker polls MongoDB every
  `POLL_INTERVAL_SECONDS`, as it always did. After an outage it logs one warning, keeps
  working, and tries Redis again every 5 seconds without restarting. The poll also runs when
  Redis has no message, which picks up jobs pushed while Redis was down and jobs left
  `running` after a crash.
- **Concurrency.** `AGENT_CONCURRENCY` (default 2) is the most jobs running at once.
- `GET /health` reports `redis`: `up`, `down` or `disabled`.

## Busy model

When Gemini answers 429 or 503, each model call is retried up to 3 times, waiting 2, 5 and 12
seconds. If it still fails and `LLM_FALLBACK_MODEL` is set, that call runs once on the fallback
model. If that fails too, or no fallback is set, the job is marked `failed` with a message that
says the model is busy. Other errors are not retried.

The plan, repurpose and review agents also stop waiting for Gemini after 180 seconds and go
straight to the fallback. Transcribing and Reach Score always use Gemini.

## Which model writes

The plan, repurpose and review agents ask these in order, for each step, and take the first
usable answer. A model without a key is skipped, so with neither key set only Gemini is used.

1. **Groq.** Free plan: 8,000 tokens a minute and 100 requests a day
   (https://console.groq.com/settings/limits). A source too long for that is not sent to it.
2. **OpenRouter.** Free models: 20 requests a minute and 50 a day. Free hosts may train on what
   they are sent; https://openrouter.ai/settings/privacy decides which hosts are allowed.
3. **Gemini**, with the retries above, then `LLM_FALLBACK_MODEL`.
4. **Groq** once more, after waiting for its next minute.

## Run

```sh
.venv/Scripts/uvicorn app.main:app --port 8000      # GET http://localhost:8000/health
```

## Test and lint

```sh
.venv/Scripts/pytest                                # tests use a fake crew and mongomock
.venv/Scripts/ruff check .
```
