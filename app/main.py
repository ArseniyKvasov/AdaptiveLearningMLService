from __future__ import annotations

from contextlib import asynccontextmanager
import os

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.requests import Request
from fastapi.responses import JSONResponse

from app.config import load_settings
from app.runtime import AdaptiveLearningRuntime, build_runtime
from app.schemas import (
    ChunkAnalyzeRequest,
    GradeOpenAnswersRequest,
    HealthResponse,
    LessonSummaryRequest,
    PracticeSummaryRequest,
    QuizRequest,
    TaskEnvelope,
    TeacherAnalysisAggregateRequest,
    TranscribeChunkForm,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    settings = load_settings()
    runtime = build_runtime(settings)
    app.state.settings = settings
    app.state.runtime = runtime
    await runtime.start()
    try:
        yield
    finally:
        await runtime.stop()


app = FastAPI(title="Adaptive Learning ML Service", version="v1", lifespan=lifespan)


def get_runtime(request: Request) -> AdaptiveLearningRuntime:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="Service runtime is not ready.")
    return runtime


def require_api_key(x_api_key: str = Header(default="")) -> None:
    settings = getattr(app.state, "settings", None)
    expected_api_key = getattr(settings, "api_key", None) if settings is not None else os.getenv("API_KEY")
    if not expected_api_key or x_api_key != expected_api_key:
        raise HTTPException(status_code=401, detail="Invalid API key.")


def _validation_message(exc: RequestValidationError) -> str:
    messages: list[str] = []
    for error in exc.errors():
        location = [str(part) for part in error.get("loc", ()) if part != "body"]
        field = ".".join(location) if location else "request"
        messages.append(f"{field}: {error.get('msg', 'Invalid value.')}")
    return "; ".join(messages) if messages else "Invalid request."


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": _validation_message(exc)})


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return JSONResponse(status_code=exc.status_code, content={"detail": detail})


@app.exception_handler(Exception)
async def generic_exception_handler(_: Request, __: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


@app.get("/health", response_model=HealthResponse)
async def health(runtime: AdaptiveLearningRuntime = Depends(get_runtime)) -> HealthResponse:
    state = await runtime.health()
    return HealthResponse(
        redis_ok=state["redis_ok"],
        google_ok=state["google_ok"],
        transcription_ok=state["transcription_ok"],
        transcription_mode=runtime.settings.transcription_mode,
    )


@app.post("/transcribe-chunk", response_model=TaskEnvelope, status_code=202)
async def transcribe_chunk(
    chunk_id: int = Form(...),
    start_ms: int = Form(...),
    end_ms: int = Form(...),
    audio_file: UploadFile = File(...),
    _: None = Depends(require_api_key),
    runtime: AdaptiveLearningRuntime = Depends(get_runtime),
) -> TaskEnvelope:
    try:
        form = TranscribeChunkForm(chunk_id=chunk_id, start_ms=start_ms, end_ms=end_ms)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not audio_file.filename:
        raise HTTPException(status_code=400, detail="audio_file filename is required.")

    try:
        return await runtime.submit_transcribe_chunk(form=form, audio_file=audio_file)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        await audio_file.close()


@app.post("/chunk-analyze", response_model=TaskEnvelope, status_code=202)
async def chunk_analyze(
    payload: ChunkAnalyzeRequest,
    _: None = Depends(require_api_key),
    runtime: AdaptiveLearningRuntime = Depends(get_runtime),
) -> TaskEnvelope:
    try:
        return await runtime.submit_task("chunk-analyze", payload.model_dump(mode="json"))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/teacher-analysis-aggregate", response_model=TaskEnvelope, status_code=202)
async def teacher_analysis_aggregate(
    payload: TeacherAnalysisAggregateRequest,
    _: None = Depends(require_api_key),
    runtime: AdaptiveLearningRuntime = Depends(get_runtime),
) -> TaskEnvelope:
    try:
        return await runtime.submit_task("teacher-analysis-aggregate", payload.model_dump(mode="json"))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/lesson-summary", response_model=TaskEnvelope, status_code=202)
async def lesson_summary(
    payload: LessonSummaryRequest,
    _: None = Depends(require_api_key),
    runtime: AdaptiveLearningRuntime = Depends(get_runtime),
) -> TaskEnvelope:
    try:
        return await runtime.submit_task("lesson-summary", payload.model_dump(mode="json"))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/quiz", response_model=TaskEnvelope, status_code=202)
async def quiz(
    payload: QuizRequest,
    _: None = Depends(require_api_key),
    runtime: AdaptiveLearningRuntime = Depends(get_runtime),
) -> TaskEnvelope:
    try:
        return await runtime.submit_task("quiz", payload.model_dump(mode="json"))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/practice-summary", response_model=TaskEnvelope, status_code=202)
async def practice_summary(
    payload: PracticeSummaryRequest,
    _: None = Depends(require_api_key),
    runtime: AdaptiveLearningRuntime = Depends(get_runtime),
) -> TaskEnvelope:
    try:
        return await runtime.submit_task("practice-summary", payload.model_dump(mode="json"))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/grade-open-answers", response_model=TaskEnvelope, status_code=202)
async def grade_open_answers(
    payload: GradeOpenAnswersRequest,
    _: None = Depends(require_api_key),
    runtime: AdaptiveLearningRuntime = Depends(get_runtime),
) -> TaskEnvelope:
    try:
        return await runtime.submit_task("grade-open-answers", payload.model_dump(mode="json"))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/tasks/{job_id}", response_model=TaskEnvelope)
async def task_status(
    job_id: str,
    _: None = Depends(require_api_key),
    runtime: AdaptiveLearningRuntime = Depends(get_runtime),
) -> TaskEnvelope:
    record = await runtime.get_task(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return record
