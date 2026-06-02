from __future__ import annotations

from datetime import datetime
from typing import Any, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


TaskType = Literal[
    "transcribe-chunk",
    "chunk-analyze",
    "teacher-analysis-aggregate",
    "lesson-summary",
    "quiz",
    "practice-summary",
    "grade-open-answers",
]

TaskStatus = Literal["queued", "running", "succeeded", "failed"]
QueueName = Literal["transcribe", "analysis"]


class HealthResponse(StrictModel):
    ok: bool = True
    service: str = "adaptive-learning-ml-service"
    version: str = "v1"
    redis_ok: bool = False
    google_ok: bool = False
    transcription_ok: bool = False
    transcription_mode: Literal["local", "groq"]


class TranscriptItem(StrictModel):
    start_ms: int = Field(ge=0)
    text: str = Field(min_length=1)


class ChunkAnalyzeRequest(StrictModel):
    chunk_id: int = Field(ge=0)
    start_time: str = Field(min_length=1)
    end_time: str = Field(min_length=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    transcript: list[TranscriptItem] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_time_range(self) -> "ChunkAnalyzeRequest":
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms.")
        return self


class ChunkAnalyzeResult(StrictModel):
    chunk_id: int = Field(ge=0)
    key_points: list[str] = Field(min_length=1)


class TeacherAnalysisAggregateRequest(StrictModel):
    chunk_analyses: list[ChunkAnalyzeResult] = Field(min_length=1)


class TeacherAnalysisSummary(StrictModel):
    lesson_format: str = Field(min_length=1)
    audience_engagement: str = Field(min_length=1)
    lesson_structure: str = Field(min_length=1)
    material_explanation: str = Field(min_length=1)
    teacher_recommendation: str = Field(min_length=1)
    flags: str = Field(min_length=1)


class TeacherAnalysisAggregateResult(StrictModel):
    speech_analysis: TeacherAnalysisSummary


class LessonSummaryRequest(StrictModel):
    topic_hint: str = ""
    key_points: list[str] = Field(min_length=1)


class SummaryItem(StrictModel):
    subtopic: str = Field(min_length=1)
    content: str = Field(min_length=1)


class LessonSummaryResult(StrictModel):
    summary: list[SummaryItem] = Field(min_length=1)


class QuizBaseQuestion(StrictModel):
    question_id: int = Field(ge=1)
    question_text: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    subtopic: str = Field(min_length=1)


class QuizMultipleChoiceQuestion(QuizBaseQuestion):
    question_type: Literal["multiple_choice"] = "multiple_choice"
    options: list[str] = Field(min_length=2)
    correct_answer: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_correct_answer(self) -> "QuizMultipleChoiceQuestion":
        if self.correct_answer >= len(self.options):
            raise ValueError("correct_answer must reference a valid option index.")
        return self


class QuizOpenEndedQuestion(QuizBaseQuestion):
    question_type: Literal["open_ended"] = "open_ended"
    options: None = None
    correct_answer: str = Field(min_length=1)


QuizQuestion = Annotated[
    QuizMultipleChoiceQuestion | QuizOpenEndedQuestion,
    Field(discriminator="question_type"),
]


class QuizRequest(StrictModel):
    summary: list[SummaryItem] = Field(min_length=1)
    mcq_count: int = Field(ge=1, le=50)
    open_count: int = Field(ge=0, le=50)


class QuizResult(StrictModel):
    quiz: list[QuizQuestion] = Field(min_length=1)


class PracticeSummaryRequest(StrictModel):
    weak_subtopics: list[str] = Field(min_length=1)
    summary: list[SummaryItem] = Field(min_length=1)
    quiz: list[QuizQuestion] = Field(min_length=1)
    transcript: list[TranscriptItem] = Field(min_length=1)


class PracticeSummaryResult(StrictModel):
    summary: list[SummaryItem] = Field(min_length=1)


class GradeAnswerItem(StrictModel):
    question_id: str = Field(min_length=1)
    question_text: str = Field(min_length=1)
    correct_answer: str = Field(min_length=1)
    student_answer: str = Field(min_length=1)


class GradeOpenAnswersRequest(StrictModel):
    answers: list[GradeAnswerItem] = Field(min_length=1)


class GradeScoreItem(StrictModel):
    question_id: str = Field(min_length=1)
    score: int = Field(ge=0, le=1)


class GradeOpenAnswersResult(StrictModel):
    scores: list[GradeScoreItem] = Field(min_length=1)


class TranscribeChunkForm(StrictModel):
    chunk_id: int = Field(ge=0)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_time_range(self) -> "TranscribeChunkForm":
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be greater than start_ms.")
        return self


class TranscribeChunkJobPayload(StrictModel):
    file_path: str = Field(min_length=1)
    original_filename: str = Field(min_length=1)
    content_type: str = Field(min_length=1)
    chunk_id: int = Field(ge=0)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)


class TranscribeChunkResult(StrictModel):
    transcript: list[TranscriptItem] = Field(min_length=1)


class TaskEnvelope(StrictModel):
    schema_version: Literal["v1"] = "v1"
    task_type: TaskType
    job_id: str = Field(min_length=1)
    status: TaskStatus
    result: Any | None = None
    error: str | None = None

    @model_validator(mode="after")
    def validate_envelope(self) -> "TaskEnvelope":
        if self.status in {"queued", "running"}:
            if self.result is not None:
                raise ValueError("result must be null while job is queued or running.")
            if self.error is not None:
                raise ValueError("error must be null while job is queued or running.")
        elif self.status == "succeeded":
            if self.result is None:
                raise ValueError("result is required when job succeeds.")
            if self.error is not None:
                raise ValueError("error must be null when job succeeds.")
        elif self.status == "failed":
            if self.error is None or not str(self.error).strip():
                raise ValueError("error is required when job fails.")
            if self.result is not None:
                raise ValueError("result must be null when job fails.")
        return self


class JobRecord(StrictModel):
    job_id: str = Field(min_length=1)
    task_type: TaskType
    queue_name: QueueName
    status: TaskStatus
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    lease_expires_at: datetime | None = None
    result: Any | None = None
    error: str | None = None
    input_path: str | None = None
    retention_expires_at: datetime | None = None

    @model_validator(mode="after")
    def validate_job_state(self) -> "JobRecord":
        TaskEnvelope(
            task_type=self.task_type,
            job_id=self.job_id,
            status=self.status,
            result=self.result,
            error=self.error,
        )
        return self

    def to_envelope(self) -> TaskEnvelope:
        return TaskEnvelope(
            task_type=self.task_type,
            job_id=self.job_id,
            status=self.status,
            result=self.result,
            error=self.error,
        )

    def to_storage_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_storage_payload(cls, payload: dict[str, Any]) -> "JobRecord":
        return cls.model_validate(payload)
