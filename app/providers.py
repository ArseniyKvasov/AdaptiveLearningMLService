from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Protocol

from google import genai
from groq import Groq

from app.prompts import GRADE_PROMPT, LESSON_SUMMARY_PROMPT, PRACTICE_SUMMARY_PROMPT, QUIZ_PROMPT
from app.schemas import (
    ChunkAnalyzeRequest,
    ChunkAnalyzeResult,
    GradeOpenAnswersRequest,
    GradeOpenAnswersResult,
    LessonSummaryRequest,
    LessonSummaryResult,
    PracticeSummaryRequest,
    PracticeSummaryResult,
    QuizRequest,
    QuizResult,
    TeacherAnalysisAggregateRequest,
    TeacherAnalysisAggregateResult,
    TranscriptItem,
    TranscribeChunkResult,
)

try:
    from faster_whisper import WhisperModel
except Exception:  # pragma: no cover - optional import failure is handled at runtime.
    WhisperModel = None  # type: ignore[assignment]


class TranscriptionProvider(Protocol):
    async def transcribe(self, *, file_path: Path) -> TranscribeChunkResult: ...

    async def ready(self) -> bool: ...

    async def close(self) -> None: ...


class LocalTranscriptionProvider:
    def __init__(
        self,
        *,
        model_name: str,
        device: str = "auto",
        compute_type: str = "auto",
        preload: bool = True,
    ) -> None:
        if WhisperModel is None:
            raise RuntimeError("faster-whisper is required for TRANSCRIPTION_MODE=local.")
        self._model_name = model_name
        self._device = self._resolve_device(device)
        self._compute_type = self._resolve_compute_type(compute_type, self._device)
        self._model: WhisperModel | None = None
        if preload:
            self._model = self._load_model()

    def _load_model(self) -> WhisperModel:
        return WhisperModel(
            self._model_name,
            device=self._device,
            compute_type=self._compute_type,
        )

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @staticmethod
    def _resolve_compute_type(compute_type: str, device: str) -> str:
        if compute_type != "auto":
            return compute_type
        return "float16" if device == "cuda" else "int8"

    def _ensure_model(self) -> WhisperModel:
        if self._model is None:
            self._model = self._load_model()
        return self._model

    async def transcribe(self, *, file_path: Path) -> TranscribeChunkResult:
        model = self._ensure_model()

        def _run() -> list[TranscriptItem]:
            segments, _info = model.transcribe(
                str(file_path),
                vad_filter=True,
                beam_size=1,
                temperature=0.0,
            )
            items: list[TranscriptItem] = []
            for segment in segments:
                text = (getattr(segment, "text", "") or "").strip()
                if not text:
                    continue
                start_ms = int(round(float(getattr(segment, "start", 0.0) or 0.0) * 1000))
                items.append(TranscriptItem(start_ms=start_ms, text=text))
            return items

        transcript = await asyncio.to_thread(_run)
        if not transcript:
            raise RuntimeError("Local transcription returned no speech segments.")
        return TranscribeChunkResult(transcript=transcript)

    async def ready(self) -> bool:
        try:
            self._ensure_model()
            return True
        except Exception:
            return False

    async def close(self) -> None:
        return None


class GroqTranscriptionProvider:
    def __init__(self, *, api_key: str, model_name: str = "whisper-large-v3-turbo") -> None:
        self._client = Groq(api_key=api_key)
        self._model_name = model_name

    async def transcribe(self, *, file_path: Path) -> TranscribeChunkResult:
        def _run() -> Any:
            with file_path.open("rb") as audio_file:
                return self._client.audio.transcriptions.create(
                    file=audio_file,
                    model=self._model_name,
                    response_format="verbose_json",
                    temperature=0.0,
                )

        response = await asyncio.to_thread(_run)
        transcript: list[TranscriptItem] = []
        segments = getattr(response, "segments", None) or []
        for segment in segments:
            text = (getattr(segment, "text", "") or "").strip()
            if not text:
                continue
            transcript.append(
                TranscriptItem(
                    start_ms=int(round(float(getattr(segment, "start", 0.0) or 0.0) * 1000)),
                    text=text,
                )
            )
        if not transcript:
            text = (getattr(response, "text", "") or "").strip()
            if text:
                transcript.append(TranscriptItem(start_ms=0, text=text))
        if not transcript:
            raise RuntimeError("Groq transcription returned no text.")
        return TranscribeChunkResult(transcript=transcript)

    async def ready(self) -> bool:
        return True

    async def close(self) -> None:
        return None


class GenerationProvider(Protocol):
    async def chunk_analyze(self, request: ChunkAnalyzeRequest) -> ChunkAnalyzeResult: ...

    async def teacher_analysis_aggregate(
        self, request: TeacherAnalysisAggregateRequest
    ) -> TeacherAnalysisAggregateResult: ...

    async def lesson_summary(self, request: LessonSummaryRequest) -> LessonSummaryResult: ...

    async def quiz(self, request: QuizRequest) -> QuizResult: ...

    async def practice_summary(self, request: PracticeSummaryRequest) -> PracticeSummaryResult: ...

    async def grade_open_answers(self, request: GradeOpenAnswersRequest) -> GradeOpenAnswersResult: ...

    async def ready(self) -> bool: ...

    async def close(self) -> None: ...


class GoogleGenerationProvider:
    def __init__(self, *, api_key: str, model_names: tuple[str, ...]) -> None:
        if not model_names:
            raise RuntimeError("At least one Google generation model must be configured.")
        self._client = genai.Client(api_key=api_key)
        self._model_names = model_names
        self._rotation_index = 0
        self._rotation_lock = asyncio.Lock()

    async def ready(self) -> bool:
        return True

    async def close(self) -> None:
        return None

    async def chunk_analyze(self, request: ChunkAnalyzeRequest) -> ChunkAnalyzeResult:
        prompt = self._build_chunk_analyze_prompt(request)
        data = await self._generate_json(prompt, request_name="chunk-analyze")
        result = ChunkAnalyzeResult.model_validate(data)
        return result

    async def teacher_analysis_aggregate(
        self, request: TeacherAnalysisAggregateRequest
    ) -> TeacherAnalysisAggregateResult:
        prompt = self._build_teacher_analysis_prompt(request)
        data = await self._generate_json(prompt, request_name="teacher-analysis-aggregate")
        return TeacherAnalysisAggregateResult.model_validate(data)

    async def lesson_summary(self, request: LessonSummaryRequest) -> LessonSummaryResult:
        prompt = self._build_lesson_summary_prompt(request)
        data = await self._generate_json(prompt, request_name="lesson-summary")
        return LessonSummaryResult.model_validate(data)

    async def quiz(self, request: QuizRequest) -> QuizResult:
        prompt = self._build_quiz_prompt(request)
        data = await self._generate_json(prompt, request_name="quiz")
        result = QuizResult.model_validate(data)
        self._validate_quiz_counts(result, request)
        return result

    async def practice_summary(self, request: PracticeSummaryRequest) -> PracticeSummaryResult:
        prompt = self._build_practice_summary_prompt(request)
        data = await self._generate_json(prompt, request_name="practice-summary")
        return PracticeSummaryResult.model_validate(data)

    async def grade_open_answers(self, request: GradeOpenAnswersRequest) -> GradeOpenAnswersResult:
        prompt = self._build_grade_open_answers_prompt(request)
        data = await self._generate_json(prompt, request_name="grade-open-answers")
        return GradeOpenAnswersResult.model_validate(data)

    async def _generate_json(self, prompt: str, *, request_name: str) -> Any:
        last_error: Exception | None = None
        for model_name in await self._rotation_models():
            try:
                response = await asyncio.to_thread(
                    self._client.models.generate_content,
                    model=model_name,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "temperature": 0.0,
                    },
                )
                text = getattr(response, "text", None)
                if not text:
                    text = self._extract_response_text(response)
                if not text:
                    raise RuntimeError(f"{request_name}: Google returned an empty response.")
                return json.loads(text)
            except Exception as exc:  # noqa: PERF203 - we need the retry chain
                last_error = exc
                continue
        raise RuntimeError(f"{request_name}: failed for all configured models.") from last_error

    async def _rotation_models(self) -> list[str]:
        async with self._rotation_lock:
            index = self._rotation_index
            self._rotation_index = (self._rotation_index + 1) % len(self._model_names)
        primary = self._model_names[index % len(self._model_names)]
        ordered = [primary]
        for model_name in self._model_names:
            if model_name != primary:
                ordered.append(model_name)
        return ordered

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                text = getattr(part, "text", None)
                if text:
                    return text
        return ""

    @staticmethod
    def _build_chunk_analyze_prompt(request: ChunkAnalyzeRequest) -> str:
        return (
            "You are building a chunk analysis for an educational transcript.\n"
            "Return only valid JSON with exactly the following shape:\n"
            '{"chunk_id": 0, "key_points": ["..."]}\n'
            "Rules:\n"
            "- chunk_id must match the input.\n"
            "- key_points must be a non-empty array of concise Russian bullet-style statements.\n"
            "- Do not include any extra keys.\n\n"
            f"Input JSON:\n{request.model_dump_json(indent=2, exclude_none=True)}"
        )

    @staticmethod
    def _build_teacher_analysis_prompt(request: TeacherAnalysisAggregateRequest) -> str:
        return (
            "Aggregate chunk analyses into a single teacher speech analysis.\n"
            "Return only valid JSON with this shape:\n"
            "{"
            '"speech_analysis": {'
            '"lesson_format": "...",'
            '"audience_engagement": "...",'
            '"lesson_structure": "...",'
            '"material_explanation": "...",'
            '"teacher_recommendation": "...",'
            '"flags": "..."'
            "}"
            "}\n"
            "Rules:\n"
            "- Every value must be a non-empty Russian sentence or short paragraph.\n"
            "- Do not include any extra keys.\n\n"
            f"Input JSON:\n{request.model_dump_json(indent=2, exclude_none=True)}"
        )

    @staticmethod
    def _build_lesson_summary_prompt(request: LessonSummaryRequest) -> str:
        return f"{LESSON_SUMMARY_PROMPT}\n\nВходные данные:\n{request.model_dump_json(indent=2, exclude_none=True)}"

    @staticmethod
    def _build_quiz_prompt(request: QuizRequest) -> str:
        return (
            f"{QUIZ_PROMPT}\n\n"
            f"Количество multiple_choice: {request.mcq_count}\n"
            f"Количество open_ended: {request.open_count}\n\n"
            f"Входные данные:\n{request.model_dump_json(indent=2, exclude_none=True)}"
        )

    @staticmethod
    def _build_practice_summary_prompt(request: PracticeSummaryRequest) -> str:
        return f"{PRACTICE_SUMMARY_PROMPT}\n\nВходные данные:\n{request.model_dump_json(indent=2, exclude_none=True)}"

    @staticmethod
    def _build_grade_open_answers_prompt(request: GradeOpenAnswersRequest) -> str:
        return f"{GRADE_PROMPT}\n\nВходные данные:\n{request.model_dump_json(indent=2, exclude_none=True)}"

    @staticmethod
    def _validate_quiz_counts(result: QuizResult, request: QuizRequest) -> None:
        mcq_items = [item for item in result.quiz if item.question_type == "multiple_choice"]
        open_items = [item for item in result.quiz if item.question_type == "open_ended"]
        if len(mcq_items) != request.mcq_count:
            raise RuntimeError(
                f"quiz: expected {request.mcq_count} multiple_choice questions, got {len(mcq_items)}."
            )
        if len(open_items) != request.open_count:
            raise RuntimeError(
                f"quiz: expected {request.open_count} open_ended questions, got {len(open_items)}."
            )
        expected_total = request.mcq_count + request.open_count
        if len(result.quiz) != expected_total:
            raise RuntimeError(f"quiz: expected {expected_total} total questions, got {len(result.quiz)}.")
