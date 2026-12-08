import os
from dataclasses import dataclass

DEFAULT_LLM_MODEL = "gemini/gemini-3.8-flash"


def _bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    mongodb_uri: str | None
    llm_model: str
    gemini_api_key: str | None
    crew_max_tokens: int
    poll_interval_seconds: float
    job_stale_minutes: float
    worker_enabled: bool
    use_fake_crew: bool
    fake_crew_delay_seconds: float


def load_settings() -> Settings:
    return Settings(
        mongodb_uri=os.getenv("MONGODB_URI"),
        llm_model=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        crew_max_tokens=int(os.getenv("CREW_MAX_TOKENS", "16000")),
        poll_interval_seconds=float(os.getenv("POLL_INTERVAL_SECONDS", "5")),
        job_stale_minutes=float(os.getenv("JOB_STALE_MINUTES", "15")),
        worker_enabled=_bool(os.getenv("WORKER_ENABLED"), True),
        use_fake_crew=_bool(os.getenv("USE_FAKE_CREW"), False),
        fake_crew_delay_seconds=float(os.getenv("FAKE_CREW_DELAY_SECONDS", "3")),
    )
