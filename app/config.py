from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip()


def _int_env(name: str, default: int, *, minimum: int = 1) -> int:
    raw_value = _env(name)
    if raw_value is None:
        return default
    try:
        parsed = int(raw_value)
    except ValueError:
        return default
    return max(minimum, parsed)


def _bool_env(name: str, default: bool = False) -> bool:
    raw_value = _env(name)
    if raw_value is None:
        return default
    return raw_value.lower() in {"1", "true", "yes", "on"}


def _split_csv(value: str | None, fallback: tuple[str, ...]) -> tuple[str, ...]:
    if not value:
        return fallback
    items = [item.strip() for item in value.split(",") if item.strip()]
    return tuple(items) if items else fallback


@dataclass(slots=True)
class Settings:
    api_key: str
    redis_url: str
    transcription_mode: str
    gemini_api_key: str
    groq_api_key: str | None
    gemma_models: tuple[str, ...]
    transcription_model: str
    local_whisper_device: str
    local_whisper_compute_type: str
    data_dir: Path
    job_ttl_seconds: int
    queue_lease_seconds: int
    transcribe_workers: int
    analysis_workers: int
    queue_reclaim_interval_seconds: int
    cleanup_interval_seconds: int
    max_queue_depth: int
    preload_local_model: bool

    @property
    def queue_counts(self) -> dict[str, int]:
        return {
            "transcribe": self.transcribe_workers,
            "analysis": self.analysis_workers,
        }


def load_settings() -> Settings:
    api_key = _env("API_KEY")
    if not api_key:
        raise RuntimeError("API_KEY is required.")

    gemini_api_key = _env("GEMINI_API_KEY")
    if not gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is required.")

    transcription_mode = (_env("TRANSCRIPTION_MODE", "local") or "local").lower()
    if transcription_mode not in {"local", "groq"}:
        raise RuntimeError("TRANSCRIPTION_MODE must be either 'local' or 'groq'.")

    groq_api_key = _env("GROQ_API_KEY")
    if transcription_mode == "groq" and not groq_api_key:
        raise RuntimeError("GROQ_API_KEY is required when TRANSCRIPTION_MODE=groq.")

    data_dir = Path(_env("DATA_DIR", "./data") or "./data").resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "uploads").mkdir(parents=True, exist_ok=True)

    gemma_models = _split_csv(
        _env("GEMMA_MODELS"),
        fallback=("gemma-4-26b", "gemma-4-31b"),
    )
    if not gemma_models:
        raise RuntimeError("At least one Gemini/Gemma generation model must be configured.")

    return Settings(
        api_key=api_key,
        redis_url=_env("REDIS_URL", "redis://localhost:6379/0") or "redis://localhost:6379/0",
        transcription_mode=transcription_mode,
        gemini_api_key=gemini_api_key,
        groq_api_key=groq_api_key,
        gemma_models=gemma_models,
        transcription_model=_env("LOCAL_WHISPER_MODEL", "whisper-large-v3-turbo") or "whisper-large-v3-turbo",
        local_whisper_device=_env("LOCAL_WHISPER_DEVICE", "auto") or "auto",
        local_whisper_compute_type=_env("LOCAL_WHISPER_COMPUTE_TYPE", "auto") or "auto",
        data_dir=data_dir,
        job_ttl_seconds=_int_env("JOB_TTL_SECONDS", 24 * 60 * 60, minimum=60),
        queue_lease_seconds=_int_env("QUEUE_LEASE_SECONDS", 30 * 60, minimum=30),
        transcribe_workers=_int_env("TRANSCRIBE_WORKERS", 2),
        analysis_workers=_int_env("ANALYSIS_WORKERS", 4),
        queue_reclaim_interval_seconds=_int_env("QUEUE_RECLAIM_INTERVAL_SECONDS", 30, minimum=5),
        cleanup_interval_seconds=_int_env("CLEANUP_INTERVAL_SECONDS", 60, minimum=10),
        max_queue_depth=_int_env("MAX_QUEUE_DEPTH", 1000, minimum=1),
        preload_local_model=_bool_env("PRELOAD_LOCAL_WHISPER_MODEL", True),
    )
