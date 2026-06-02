from __future__ import annotations

import asyncio
import time
from pathlib import Path
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from fakeredis.aioredis import FakeRedis

import app.main as app_main
from app.config import Settings
from app.providers import GenerationProvider, TranscriptionProvider
from app.runtime import AdaptiveLearningRuntime
from app.schemas import (
    ChunkAnalyzeRequest,
    ChunkAnalyzeResult,
    GradeOpenAnswersRequest,
    GradeOpenAnswersResult,
    GradeScoreItem,
    HealthResponse,
    JobRecord,
    LessonSummaryRequest,
    LessonSummaryResult,
    PracticeSummaryRequest,
    PracticeSummaryResult,
    QuizMultipleChoiceQuestion,
    QuizOpenEndedQuestion,
    QuizRequest,
    QuizResult,
    SummaryItem,
    TeacherAnalysisAggregateRequest,
    TeacherAnalysisAggregateResult,
    TeacherAnalysisSummary,
    TranscriptItem,
    TranscribeChunkResult,
)
from app.storage import RedisJobBackend, cleanup_artifacts, utcnow


def build_settings(tmp_path: Path, *, api_key: str = "test-key", transcription_mode: str = "local") -> Settings:
    return Settings(
        api_key=api_key,
        redis_url="redis://localhost:6379/0",
        transcription_mode=transcription_mode,
        gemini_api_key="test-gemini-key",
        groq_api_key="test-groq-key" if transcription_mode == "groq" else None,
        gemma_models=("gemma-4-26b", "gemma-4-31b"),
        transcription_model="whisper-large-v3-turbo",
        local_whisper_device="cpu",
        local_whisper_compute_type="int8",
        data_dir=tmp_path / "data",
        job_ttl_seconds=3600,
        queue_lease_seconds=60,
        transcribe_workers=1,
        analysis_workers=1,
        queue_reclaim_interval_seconds=1,
        cleanup_interval_seconds=1,
        max_queue_depth=100,
        preload_local_model=False,
    )


class FakeTranscriptionProvider(TranscriptionProvider):
    def __init__(self) -> None:
        self.seen_paths: list[Path] = []

    async def transcribe(self, *, file_path: Path) -> TranscribeChunkResult:
        self.seen_paths.append(file_path)
        text = file_path.read_text(encoding="utf-8", errors="ignore").strip() or "transcribed chunk"
        return TranscribeChunkResult(transcript=[TranscriptItem(start_ms=0, text=text)])

    async def ready(self) -> bool:
        return True

    async def close(self) -> None:
        return None


class FakeGenerationProvider(GenerationProvider):
    async def chunk_analyze(self, request: ChunkAnalyzeRequest) -> ChunkAnalyzeResult:
        first_line = request.transcript[0].text
        return ChunkAnalyzeResult(chunk_id=request.chunk_id, key_points=[f"{request.chunk_id}: {first_line}"])

    async def teacher_analysis_aggregate(
        self, request: TeacherAnalysisAggregateRequest
    ) -> TeacherAnalysisAggregateResult:
        joined = ", ".join(item.key_points[0] for item in request.chunk_analyses)
        return TeacherAnalysisAggregateResult(
            speech_analysis=TeacherAnalysisSummary(
                lesson_format="Лекция с практическими объяснениями",
                audience_engagement=f"Студенты вовлечены через чанки: {joined}",
                lesson_structure="Структура последовательная и логичная",
                material_explanation="Материал раскрывается с примерами и пояснениями",
                teacher_recommendation="Продолжайте задавать проверочные вопросы",
                flags="Замечаний по тону нет",
            )
        )

    async def lesson_summary(self, request: LessonSummaryRequest) -> LessonSummaryResult:
        topic = request.topic_hint or request.key_points[0]
        return LessonSummaryResult(
            summary=[
                SummaryItem(subtopic="Введение", content=f"Ключевая тема: {topic}"),
                SummaryItem(subtopic="Практика", content="Разберите материал на коротких примерах."),
            ]
        )

    async def quiz(self, request: QuizRequest) -> QuizResult:
        items: list[QuizMultipleChoiceQuestion | QuizOpenEndedQuestion] = []
        for idx in range(request.mcq_count):
            items.append(
                QuizMultipleChoiceQuestion(
                    question_id=idx + 1,
                    question_text=f"MCQ {idx + 1}",
                    options=["A", "B", "C"],
                    correct_answer=1,
                    explanation="Потому что так правильно.",
                    subtopic=request.summary[0].subtopic,
                )
            )
        for idx in range(request.open_count):
            question_id = request.mcq_count + idx + 1
            items.append(
                QuizOpenEndedQuestion(
                    question_id=question_id,
                    question_text=f"Open {idx + 1}",
                    correct_answer="Ответ",
                    explanation="Открытый ответ должен содержать основную мысль.",
                    subtopic=request.summary[0].subtopic,
                )
            )
        return QuizResult(quiz=items)

    async def practice_summary(self, request: PracticeSummaryRequest) -> PracticeSummaryResult:
        return PracticeSummaryResult(
            summary=[
                SummaryItem(
                    subtopic=request.weak_subtopics[0],
                    content="Повторите этот фрагмент по конспекту и ещё раз решите задания.",
                )
            ]
        )

    async def grade_open_answers(self, request: GradeOpenAnswersRequest) -> GradeOpenAnswersResult:
        scores = [
            GradeScoreItem(
                question_id=item.question_id,
                score=1 if item.student_answer.strip().lower() == item.correct_answer.strip().lower() else 0,
            )
            for item in request.answers
        ]
        return GradeOpenAnswersResult(scores=scores)

    async def ready(self) -> bool:
        return True

    async def close(self) -> None:
        return None


def build_runtime(tmp_path: Path, *, transcription_mode: str = "local") -> tuple[AdaptiveLearningRuntime, Settings, FakeRedis]:
    settings = build_settings(tmp_path, transcription_mode=transcription_mode)
    backend_client = FakeRedis(decode_responses=True)
    backend = RedisJobBackend(backend_client)
    runtime = AdaptiveLearningRuntime(
        settings=settings,
        backend=backend,
        transcription_provider=FakeTranscriptionProvider(),
        generation_provider=FakeGenerationProvider(),
    )
    return runtime, settings, backend_client


def make_client(monkeypatch: pytest.MonkeyPatch, runtime: AdaptiveLearningRuntime, settings: Settings) -> TestClient:
    monkeypatch.setattr(app_main, "load_settings", lambda: settings)
    monkeypatch.setattr(app_main, "build_runtime", lambda _: runtime)
    return TestClient(app_main.app)


def wait_for_job(client: TestClient, job_id: str, headers: dict[str, str], *, timeout: float = 5.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout
    last_body: dict[str, object] | None = None
    while time.monotonic() < deadline:
        response = client.get(f"/tasks/{job_id}", headers=headers)
        assert response.status_code == 200
        body = response.json()
        last_body = body
        if body["status"] in {"succeeded", "failed"}:
            return body
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish in time. Last body: {last_body}")


@pytest.mark.asyncio
async def test_restart_resilience_with_shared_redis_backend(tmp_path: Path) -> None:
    runtime, settings, backend_client = build_runtime(tmp_path)
    queued = await runtime.submit_task(
        "lesson-summary",
        {"topic_hint": "Геометрия", "key_points": ["Треугольники", "Площади"]},
    )
    assert queued.status == "queued"

    await runtime.start()
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            current = await runtime.get_task(queued.job_id)
            assert current is not None
            if current.status == "succeeded":
                assert current.result["summary"][0]["subtopic"] == "Введение"
                break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError("Queued job was not processed after runtime restart.")
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_ttl_cleanup_removes_job_and_artifact(tmp_path: Path) -> None:
    backend_client = FakeRedis(decode_responses=True)
    backend = RedisJobBackend(backend_client)
    settings = build_settings(tmp_path)
    runtime = AdaptiveLearningRuntime(
        settings=settings,
        backend=backend,
        transcription_provider=FakeTranscriptionProvider(),
        generation_provider=FakeGenerationProvider(),
    )

    artifact = settings.data_dir / "uploads" / "job_deadbeef" / "chunk.wav"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("payload", encoding="utf-8")
    now = utcnow()

    record = JobRecord(
        job_id="job_deadbeef",
        task_type="transcribe-chunk",
        queue_name="transcribe",
        status="succeeded",
        payload={"file_path": str(artifact)},
        created_at=now,
        updated_at=now,
        finished_at=now,
        result={"transcript": [{"start_ms": 0, "text": "payload"}]},
        retention_expires_at=now - timedelta(seconds=1),
        input_path=str(artifact),
    )
    await backend.submit(record)

    expired = await backend.purge_expired_jobs()
    assert len(expired) == 1
    cleanup_artifacts(expired[0], settings.data_dir)
    assert await backend.get("job_deadbeef") is None
    assert not artifact.exists()

    await runtime.stop()


@pytest.mark.asyncio
async def test_health_reports_backend_and_provider_readiness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, settings, _backend_client = build_runtime(tmp_path)
    client = make_client(monkeypatch, runtime, settings)

    with client:
        response = client.get("/health")
        assert response.status_code == 200
        body = HealthResponse.model_validate(response.json())
        assert body.ok is True
        assert body.redis_ok is True
        assert body.google_ok is True
        assert body.transcription_ok is True


def test_transcribe_chunk_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, settings, _backend_client = build_runtime(tmp_path)
    client = make_client(monkeypatch, runtime, settings)
    headers = {"X-API-Key": settings.api_key}

    with client:
        response = client.post(
            "/transcribe-chunk",
            headers=headers,
            data={"chunk_id": "7", "start_ms": "0", "end_ms": "1200"},
            files={"audio_file": ("chunk.wav", b"chunk audio data", "audio/wav")},
        )
        assert response.status_code == 202
        body = response.json()
        assert body["schema_version"] == "v1"
        assert body["task_type"] == "transcribe-chunk"
        assert body["status"] == "queued"
        assert body["result"] is None
        assert body["error"] is None

        finished = wait_for_job(client, body["job_id"], headers)
        assert finished["status"] == "succeeded"
        assert finished["result"]["transcript"][0]["text"] == "chunk audio data"


@pytest.mark.parametrize(
    "path,payload,expected_task_type,expected_key",
    [
        (
            "/chunk-analyze",
            {
                "chunk_id": 0,
                "start_time": "00:00:00",
                "end_time": "00:08:00",
                "start_ms": 0,
                "end_ms": 480000,
                "transcript": [{"start_ms": 0, "text": "Первый фрагмент"}],
            },
            "chunk-analyze",
            "key_points",
        ),
        (
            "/teacher-analysis-aggregate",
            {"chunk_analyses": [{"chunk_id": 0, "key_points": ["Одна мысль"]}]},
            "teacher-analysis-aggregate",
            "speech_analysis",
        ),
        (
            "/lesson-summary",
            {"topic_hint": "Физика", "key_points": ["Импульс", "Сила"]},
            "lesson-summary",
            "summary",
        ),
        (
            "/quiz",
            {"summary": [{"subtopic": "Тема 1", "content": "Описание"}], "mcq_count": 2, "open_count": 1},
            "quiz",
            "quiz",
        ),
        (
            "/practice-summary",
            {
                "weak_subtopics": ["Тема 1"],
                "summary": [{"subtopic": "Тема 1", "content": "Описание"}],
                "quiz": [
                    {
                        "question_id": 1,
                        "question_type": "multiple_choice",
                        "question_text": "Вопрос?",
                        "options": ["A", "B", "C"],
                        "correct_answer": 1,
                        "explanation": "Пояснение",
                        "subtopic": "Тема 1",
                    }
                ],
                "transcript": [{"start_ms": 0, "text": "Фрагмент"}],
            },
            "practice-summary",
            "summary",
        ),
        (
            "/grade-open-answers",
            {
                "answers": [
                    {
                        "question_id": "q1",
                        "question_text": "Вопрос?",
                        "correct_answer": "Ответ",
                        "student_answer": "Ответ",
                    }
                ]
            },
            "grade-open-answers",
            "scores",
        ),
    ],
)
def test_json_endpoints_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    payload: dict[str, object],
    expected_task_type: str,
    expected_key: str,
) -> None:
    runtime, settings, _backend_client = build_runtime(tmp_path)
    client = make_client(monkeypatch, runtime, settings)
    headers = {"X-API-Key": settings.api_key}

    with client:
        response = client.post(path, json=payload, headers=headers)
        assert response.status_code == 202
        body = response.json()
        assert body["schema_version"] == "v1"
        assert body["task_type"] == expected_task_type
        assert body["status"] == "queued"
        assert body["result"] is None
        assert body["error"] is None

        finished = wait_for_job(client, body["job_id"], headers)
        assert finished["status"] == "succeeded"
        assert expected_key in finished["result"]

        if path == "/chunk-analyze":
            assert finished["result"]["key_points"][0].startswith("0: ")
        elif path == "/teacher-analysis-aggregate":
            assert finished["result"]["speech_analysis"]["lesson_format"].startswith("Лекция")
        elif path == "/lesson-summary":
            assert finished["result"]["summary"][0]["subtopic"] == "Введение"
        elif path == "/quiz":
            assert len(finished["result"]["quiz"]) == 3
            assert sum(1 for item in finished["result"]["quiz"] if item["question_type"] == "multiple_choice") == 2
        elif path == "/practice-summary":
            assert finished["result"]["summary"][0]["subtopic"] == "Тема 1"
        elif path == "/grade-open-answers":
            assert finished["result"]["scores"][0]["score"] == 1


def test_validation_rejects_invalid_payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, settings, _backend_client = build_runtime(tmp_path)
    client = make_client(monkeypatch, runtime, settings)
    headers = {"X-API-Key": settings.api_key}

    with client:
        lesson = client.post(
            "/lesson-summary",
            json={"topic_hint": "", "key_points": []},
            headers=headers,
        )
        assert lesson.status_code == 422

        quiz = client.post(
            "/quiz",
            json={"summary": [{"subtopic": "Тема 1", "content": "Описание"}], "mcq_count": 0, "open_count": 1},
            headers=headers,
        )
        assert quiz.status_code == 422

        transcribe = client.post(
            "/transcribe-chunk",
            headers=headers,
            data={"chunk_id": "1", "start_ms": "2000", "end_ms": "1000"},
            files={"audio_file": ("chunk.wav", b"data", "audio/wav")},
        )
        assert transcribe.status_code == 422


def test_authentication_is_required(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, settings, _backend_client = build_runtime(tmp_path)
    client = make_client(monkeypatch, runtime, settings)

    with client:
        response = client.get("/tasks/job_missing")
        assert response.status_code == 401
