import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LLM_MODEL = "gemini/gemini-3.8-flash"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_OPENROUTER_MODELS = ("z-ai/glm-5.3:free", "nvidia/nemotron-3.5-super-vl:free")
# Repo-root local-storage/ (a stand-in for the S3 bucket), shared with api/.
DEFAULT_UPLOAD_DIR = str(Path(__file__).resolve().parents[2] / "local-storage")


def _bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _names(value: str | None) -> tuple[str, ...]:
    return tuple(name.strip() for name in (value or "").split(",") if name.strip())


@dataclass(frozen=True)
class Settings:
    mongodb_uri: str | None
    llm_model: str
    gemini_api_key: str | None
    llm_fallback_model: str | None
    crew_max_tokens: int
    redis_url: str | None
    poll_interval_seconds: float
    agent_concurrency: int
    stale_job_minutes: float
    worker_enabled: bool
    use_fake_crew: bool
    fake_crew_delay_seconds: float
    s3_bucket: str | None
    aws_region: str
    upload_dir: str
    # Largest video an analyze job reads; keep it equal to MAX_VIDEO_MB in api/.
    max_video_mb: int = 100
    # Optional free models that write before Gemini does (see providers.py).
    groq_api_key: str | None = None
    groq_model: str = DEFAULT_GROQ_MODEL
    groq_tokens_per_minute: int = 8000
    openrouter_api_key: str | None = None
    openrouter_models: tuple[str, ...] = DEFAULT_OPENROUTER_MODELS


def load_settings() -> Settings:
    return Settings(
        mongodb_uri=os.getenv("MONGODB_URI"),
        llm_model=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL") or None,
        crew_max_tokens=int(os.getenv("CREW_MAX_TOKENS", "16000")),
        redis_url=os.getenv("REDIS_URL") or None,
        poll_interval_seconds=float(os.getenv("POLL_INTERVAL_SECONDS", "5")),
        agent_concurrency=max(1, int(os.getenv("AGENT_CONCURRENCY", "2"))),
        # JOB_STALE_MINUTES is the old name; still read so an existing .env keeps working.
        stale_job_minutes=float(
            os.getenv("STALE_JOB_MINUTES") or os.getenv("JOB_STALE_MINUTES") or "15"
        ),
        worker_enabled=_bool(os.getenv("WORKER_ENABLED"), True),
        use_fake_crew=_bool(os.getenv("USE_FAKE_CREW"), False),
        fake_crew_delay_seconds=float(os.getenv("FAKE_CREW_DELAY_SECONDS", "3")),
        s3_bucket=os.getenv("S3_BUCKET") or None,
        aws_region=os.getenv("AWS_REGION") or "us-east-1",
        upload_dir=os.getenv("LOCAL_UPLOAD_DIR") or DEFAULT_UPLOAD_DIR,
        max_video_mb=max(1, int(os.getenv("MAX_VIDEO_MB", "100"))),
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        groq_model=os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL,
        groq_tokens_per_minute=int(os.getenv("GROQ_TOKENS_PER_MINUTE") or "8000"),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
        openrouter_models=_names(os.getenv("OPENROUTER_MODELS")) or DEFAULT_OPENROUTER_MODELS,
    )
