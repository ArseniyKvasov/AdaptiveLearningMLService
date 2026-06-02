from __future__ import annotations

import asyncio
import shutil
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable
from uuid import uuid4

from fastapi import UploadFile

from app.config import Settings
from app.providers import (
    GenerationProvider,
    GoogleGenerationProvider,
    GroqTranscriptionProvider,
    LocalTranscriptionProvider,
    TranscriptionProvider,
)
from app.schemas import (
    ChunkAnalyzeRequest,
    GradeOpenAnswersRequest,
    JobRecord,
    LessonSummaryRequest,
    PracticeSummaryRequest,
    QuizRequest,
    TaskEnvelope,
    TaskType,
    TeacherAnalysisAggregateRequest,
    TranscribeChunkForm,
    TranscribeChunkJobPayload,
)
from app.storage import JobBackend, build_redis_backend, cleanup_artifacts, utcnow


def queue_name_for_task(task_type: TaskType) -> str:
    return "transcribe" if task_type == "transcribe-chunk" else "analysis"


def _normalize_result(result: Any) -> Any:
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json")
    return result


@dataclass(slots=True)
class ServiceDependencies:
    backend: JobBackend
    transcription_provider: TranscriptionProvider
    generation_provider: GenerationProvider


class TaskQueueManager:
    def __init__(
        self,
        *,
        backend: JobBackend,
        executor: Callable[[TaskType, dict[str, Any]], Awaitable[Any]],
        worker_counts: dict[str, int],
        lease_seconds: int,
        retention_seconds: int,
        reclaim_interval_seconds: int,
        cleanup_interval_seconds: int,
        max_queue_depth: int,
        artifact_root: Path,
    ) -> None:
        self._backend = backend
        self._executor = executor
        self._worker_counts = worker_counts
        self._lease_seconds = lease_seconds
        self._retention_seconds = retention_seconds
        self._reclaim_interval_seconds = reclaim_interval_seconds
        self._cleanup_interval_seconds = cleanup_interval_seconds
        self._max_queue_depth = max_queue_depth
        self._artifact_root = artifact_root
        self._started = False
        self._tasks: list[asyncio.Task[Any]] = []

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        for queue_name, count in self._worker_counts.items():
            for _ in range(count):
                self._tasks.append(asyncio.create_task(self._worker_loop(queue_name)))
        self._tasks.append(asyncio.create_task(self._reclaim_loop()))
        self._tasks.append(asyncio.create_task(self._cleanup_loop()))

    async def stop(self) -> None:
        if not self._started:
            return
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()
        self._started = False

    async def submit(self, record: JobRecord) -> JobRecord:
        queue_length = await self._backend.queue_length(record.queue_name)
        if queue_length >= self._max_queue_depth:
            raise RuntimeError("Queue is full. Try again later.")
        await self._backend.submit(record)
        return record

    async def get(self, job_id: str) -> JobRecord | None:
        return await self._backend.get(job_id)

    async def _worker_loop(self, queue_name: str) -> None:
        while True:
            try:
                record = await self._backend.dequeue(queue_name, timeout=1)
                if record is None:
                    continue
                lease_record = await self._backend.mark_running(record.job_id, lease_seconds=self._lease_seconds)
                if lease_record is None:
                    continue
                heartbeat = asyncio.create_task(self._heartbeat_loop(record.job_id))
                try:
                    result = await self._executor(record.task_type, record.payload)
                    await self._backend.mark_succeeded(
                        record.job_id,
                        _normalize_result(result),
                        retention_seconds=self._retention_seconds,
                    )
                except Exception as exc:  # pragma: no cover - exercised in failure tests
                    await self._backend.mark_failed(
                        record.job_id,
                        str(exc),
                        retention_seconds=self._retention_seconds,
                    )
                finally:
                    heartbeat.cancel()
                    with suppress(asyncio.CancelledError):
                        await heartbeat
            except asyncio.CancelledError:
                raise
            except Exception:
                continue

    async def _heartbeat_loop(self, job_id: str) -> None:
        interval = max(5, self._lease_seconds // 3)
        while True:
            await asyncio.sleep(interval)
            await self._backend.renew_lease(job_id, lease_seconds=self._lease_seconds)

    async def _reclaim_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self._reclaim_interval_seconds)
                for queue_name in ("transcribe", "analysis"):
                    await self._backend.reclaim_stale_jobs(queue_name=queue_name, lease_seconds=self._lease_seconds)
            except asyncio.CancelledError:
                raise
            except Exception:
                continue

    async def _cleanup_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self._cleanup_interval_seconds)
                expired = await self._backend.purge_expired_jobs()
                for record in expired:
                    cleanup_artifacts(record, self._artifact_root)
            except asyncio.CancelledError:
                raise
            except Exception:
                continue


class AdaptiveLearningRuntime:
    def __init__(
        self,
        *,
        settings: Settings,
        backend: JobBackend,
        transcription_provider: TranscriptionProvider,
        generation_provider: GenerationProvider,
    ) -> None:
        self.settings = settings
        self.backend = backend
        self.transcription_provider = transcription_provider
        self.generation_provider = generation_provider
        self.queue_manager = TaskQueueManager(
            backend=backend,
            executor=self.execute_task,
            worker_counts=settings.queue_counts,
            lease_seconds=settings.queue_lease_seconds,
            retention_seconds=settings.job_ttl_seconds,
            reclaim_interval_seconds=settings.queue_reclaim_interval_seconds,
            cleanup_interval_seconds=settings.cleanup_interval_seconds,
            max_queue_depth=settings.max_queue_depth,
            artifact_root=settings.data_dir,
        )

    async def start(self) -> None:
        if not await self.backend.ping():
            raise RuntimeError("Redis backend is unavailable.")
        await self.queue_manager.start()

    async def stop(self) -> None:
        await self.queue_manager.stop()
        await self.transcription_provider.close()
        await self.generation_provider.close()
        await self.backend.close()

    async def health(self) -> dict[str, bool]:
        redis_ok = await self.backend.ping()
        google_ok = await self.generation_provider.ready()
        transcription_ok = await self.transcription_provider.ready()
        return {
            "redis_ok": redis_ok,
            "google_ok": google_ok,
            "transcription_ok": transcription_ok,
        }

    async def submit_transcribe_chunk(
        self,
        *,
        form: TranscribeChunkForm,
        audio_file: UploadFile,
    ) -> TaskEnvelope:
        job_id = f"job_{uuid4().hex}"
        upload_path = self._build_upload_path(self.settings.data_dir, job_id, audio_file)
        await self._store_upload(audio_file, upload_path)
        payload = TranscribeChunkJobPayload(
            file_path=str(upload_path),
            original_filename=audio_file.filename or "chunk.bin",
            content_type=audio_file.content_type or "application/octet-stream",
            chunk_id=form.chunk_id,
            start_ms=form.start_ms,
            end_ms=form.end_ms,
        )
        record = JobRecord(
            job_id=job_id,
            task_type="transcribe-chunk",
            queue_name="transcribe",
            status="queued",
            payload=payload.model_dump(mode="json"),
            created_at=utcnow(),
            updated_at=utcnow(),
            input_path=str(upload_path),
        )
        try:
            await self.queue_manager.submit(record)
        except Exception:
            await asyncio.to_thread(self._remove_upload_tree, upload_path)
            raise
        return record.to_envelope()

    async def submit_task(self, task_type: TaskType, payload: dict[str, Any]) -> TaskEnvelope:
        job_id = f"job_{uuid4().hex}"
        queue_name = queue_name_for_task(task_type)
        record = JobRecord(
            job_id=job_id,
            task_type=task_type,
            queue_name=queue_name,
            status="queued",
            payload=payload,
            created_at=utcnow(),
            updated_at=utcnow(),
        )
        await self.queue_manager.submit(record)
        return record.to_envelope()

    async def get_task(self, job_id: str) -> TaskEnvelope | None:
        record = await self.queue_manager.get(job_id)
        return record.to_envelope() if record else None

    async def execute_task(self, task_type: TaskType, payload: dict[str, Any]) -> Any:
        if task_type == "transcribe-chunk":
            job_payload = TranscribeChunkJobPayload.model_validate(payload)
            result = await self.transcription_provider.transcribe(file_path=Path(job_payload.file_path))
            return result
        if task_type == "chunk-analyze":
            request = ChunkAnalyzeRequest.model_validate(payload)
            return await self.generation_provider.chunk_analyze(request)
        if task_type == "teacher-analysis-aggregate":
            request = TeacherAnalysisAggregateRequest.model_validate(payload)
            return await self.generation_provider.teacher_analysis_aggregate(request)
        if task_type == "lesson-summary":
            request = LessonSummaryRequest.model_validate(payload)
            return await self.generation_provider.lesson_summary(request)
        if task_type == "quiz":
            request = QuizRequest.model_validate(payload)
            return await self.generation_provider.quiz(request)
        if task_type == "practice-summary":
            request = PracticeSummaryRequest.model_validate(payload)
            return await self.generation_provider.practice_summary(request)
        if task_type == "grade-open-answers":
            request = GradeOpenAnswersRequest.model_validate(payload)
            return await self.generation_provider.grade_open_answers(request)
        raise RuntimeError(f"Unknown task type: {task_type}")

    @staticmethod
    async def _store_upload(audio_file: UploadFile, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)

        def _copy() -> None:
            audio_file.file.seek(0)
            with destination.open("wb") as output:
                shutil.copyfileobj(audio_file.file, output)

        await asyncio.to_thread(_copy)

    @staticmethod
    def _build_upload_path(data_dir: Path, job_id: str, audio_file: UploadFile) -> Path:
        filename = Path(audio_file.filename or "chunk.bin").name
        return data_dir / "uploads" / job_id / filename

    @staticmethod
    def _remove_upload_tree(upload_path: Path) -> None:
        with suppress(OSError):
            if upload_path.exists():
                upload_path.unlink()
        with suppress(OSError):
            if upload_path.parent.exists():
                upload_path.parent.rmdir()
        with suppress(OSError):
            if upload_path.parent.parent.exists():
                upload_path.parent.parent.rmdir()


def build_runtime(settings: Settings) -> AdaptiveLearningRuntime:
    if settings.transcription_mode == "local":
        transcription_provider: TranscriptionProvider = LocalTranscriptionProvider(
            model_name=settings.transcription_model,
            device=settings.local_whisper_device,
            compute_type=settings.local_whisper_compute_type,
            preload=settings.preload_local_model,
        )
    else:
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is required when TRANSCRIPTION_MODE=groq.")
        transcription_provider = GroqTranscriptionProvider(
            api_key=settings.groq_api_key,
            model_name=settings.transcription_model,
        )

    generation_provider: GenerationProvider = GoogleGenerationProvider(
        api_key=settings.gemini_api_key,
        model_names=settings.gemma_models,
    )
    backend = build_redis_backend(settings.redis_url)
    return AdaptiveLearningRuntime(
        settings=settings,
        backend=backend,
        transcription_provider=transcription_provider,
        generation_provider=generation_provider,
    )
