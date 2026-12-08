import logging
from contextlib import asynccontextmanager
from datetime import timedelta

from fastapi import FastAPI

from app.config import Settings, load_settings
from app.crew import PlanRunner, make_plan_runner
from app.db import connect
from app.fake_crew import make_fake_plan_runner
from app.worker import Worker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

FAKE_MODEL_NAME = "fake-crew"


def plan_runner(settings: Settings) -> PlanRunner:
    """The fake crew when USE_FAKE_CREW is on (no model calls), otherwise Gemini."""
    if settings.use_fake_crew:
        log.warning("USE_FAKE_CREW is on: plan jobs get sample posts and no model is called.")
        return make_fake_plan_runner(settings.fake_crew_delay_seconds)
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to .env, or set USE_FAKE_CREW=true "
            "or WORKER_ENABLED=false."
        )
    return make_plan_runner(settings.llm_model, settings.gemini_api_key, settings.crew_max_tokens)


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
            runner = plan_runner(settings)
        except RuntimeError:
            client.close()
            raise
        worker = Worker(
            db,
            runner,
            poll_interval=settings.poll_interval_seconds,
            stale_after=timedelta(minutes=settings.job_stale_minutes),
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
        "db": db_state,
        "worker": "running" if worker and worker.running else "stopped",
        "model": FAKE_MODEL_NAME if settings.use_fake_crew else settings.llm_model,
    }
