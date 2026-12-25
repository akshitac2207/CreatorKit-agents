import logging
from contextlib import asynccontextmanager
from datetime import timedelta

from fastapi import FastAPI

from app.config import Settings, load_settings
from app.crew import FreeModels, make_plan_runner, make_repurpose_runner, make_review_runner
from app.db import connect
from app.fake_crew import (
    make_fake_plan_runner,
    make_fake_repurpose_runner,
    make_fake_review_runner,
    make_fake_transcribe_runner,
)
from app.jobs import Runners
from app.redis_queue import RedisQueue
from app.reel import make_fake_reel_runner, make_reel_runner
from app.storage import make_source_deleter, make_source_reader, make_video_reader
from app.transcribe import make_transcribe_runner
from app.worker import Worker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

FAKE_MODEL_NAME = "fake-crew"


def build_runners(settings: Settings) -> Runners:
    """The fake crews when USE_FAKE_CREW is on (no model calls), otherwise Gemini."""
    read_source = make_source_reader(settings)
    read_video = make_video_reader(settings)
    delete_source = make_source_deleter(settings)
    if settings.use_fake_crew:
        log.warning("USE_FAKE_CREW is on: jobs get sample posts and no model is called.")
        delay = settings.fake_crew_delay_seconds
        return Runners(
            plan=make_fake_plan_runner(delay),
            repurpose=make_fake_repurpose_runner(delay),
            review=make_fake_review_runner(delay),
            analyze=make_fake_reel_runner(delay),
            read_video=read_video,
            transcribe=make_fake_transcribe_runner(delay),
            read_source=read_source,
            delete_source=delete_source,
        )
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to .env, or set USE_FAKE_CREW=true "
            "or WORKER_ENABLED=false."
        )
    model = (
        settings.llm_model,
        settings.gemini_api_key,
        settings.crew_max_tokens,
        settings.llm_fallback_model,
        FreeModels(
            settings.groq_api_key,
            settings.groq_model,
            settings.groq_tokens_per_minute,
            settings.openrouter_api_key,
            settings.openrouter_models,
        ),
    )
    return Runners(
        plan=make_plan_runner(*model),
        repurpose=make_repurpose_runner(*model),
        review=make_review_runner(*model),
        analyze=make_reel_runner(
            settings.llm_model, settings.gemini_api_key, settings.llm_fallback_model
        ),
        read_video=read_video,
        transcribe=make_transcribe_runner(*model[:2], fallback_model=settings.llm_fallback_model),
        read_source=read_source,
        delete_source=delete_source,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    if not settings.mongodb_uri:
        raise RuntimeError("MONGODB_URI is not set. Copy .env.example to .env and fill it in.")

    client, db = connect(settings.mongodb_uri)
    app.state.db = db
    app.state.settings = settings
    app.state.worker = None

    if settings.worker_enabled:
        try:
            runners = build_runners(settings)
        except RuntimeError:
            client.close()
            raise
        worker = Worker(
            db,
            runners,
            poll_interval=settings.poll_interval_seconds,
            stale_after=timedelta(minutes=settings.stale_job_minutes),
            concurrency=settings.agent_concurrency,
            queue=RedisQueue(settings.redis_url) if settings.redis_url else None,
        )
        worker.start()
        app.state.worker = worker

    yield

    if app.state.worker:
        app.state.worker.stop()
    client.close()


app = FastAPI(title="CreatorKit agents", lifespan=lifespan)


@app.get("/health")
def health():
    try:
        app.state.db.command("ping")
        db_state = "up"
    except Exception:  # noqa: BLE001
        db_state = "down"
    worker = app.state.worker
    settings = app.state.settings
    return {
        "status": "ok",
        "storage": "s3" if settings.s3_bucket else "local",
        "db": db_state,
        "worker": "running" if worker and worker.running else "stopped",
        "redis": worker.redis_status if worker else "disabled",
        "model": FAKE_MODEL_NAME if settings.use_fake_crew else settings.llm_model,
    }
