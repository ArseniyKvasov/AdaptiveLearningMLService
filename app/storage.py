from __future__ import annotations

import asyncio
import json
import inspect
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

import redis.asyncio as redis_asyncio

from app.schemas import JobRecord, QueueName


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _queue_key(queue_name: QueueName) -> str:
    return f"adaptive-learning-ml:queue:{queue_name}"


def _job_key(job_id: str) -> str:
    return f"adaptive-learning-ml:job:{job_id}"


class JobBackend(Protocol):
    async def submit(self, record: JobRecord) -> None: ...

    async def get(self, job_id: str) -> JobRecord | None: ...

    async def queue_length(self, queue_name: QueueName) -> int: ...

    async def dequeue(self, queue_name: QueueName, *, timeout: int) -> JobRecord | None: ...

    async def mark_running(self, job_id: str, *, lease_seconds: int) -> JobRecord | None: ...

    async def renew_lease(self, job_id: str, *, lease_seconds: int) -> JobRecord | None: ...

    async def mark_succeeded(self, job_id: str, result: Any, *, retention_seconds: int) -> JobRecord | None: ...

    async def mark_failed(self, job_id: str, error: str, *, retention_seconds: int) -> JobRecord | None: ...

    async def reclaim_stale_jobs(self, *, queue_name: QueueName, lease_seconds: int) -> list[str]: ...

    async def purge_expired_jobs(self) -> list[JobRecord]: ...

    async def ping(self) -> bool: ...

    async def close(self) -> None: ...


class MemoryJobBackend:
    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._queues: dict[QueueName, asyncio.Queue[str]] = {
            "transcribe": asyncio.Queue(),
            "analysis": asyncio.Queue(),
        }
        self._lock = asyncio.Lock()

    async def submit(self, record: JobRecord) -> None:
        async with self._lock:
            self._jobs[record.job_id] = record
            self._queues[record.queue_name].put_nowait(record.job_id)

    async def get(self, job_id: str) -> JobRecord | None:
        async with self._lock:
            record = self._jobs.get(job_id)
            return record.model_copy(deep=True) if record else None

    async def queue_length(self, queue_name: QueueName) -> int:
        return self._queues[queue_name].qsize()

    async def dequeue(self, queue_name: QueueName, *, timeout: int) -> JobRecord | None:
        try:
            job_id = await asyncio.wait_for(self._queues[queue_name].get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None
        return await self.get(job_id)

    async def mark_running(self, job_id: str, *, lease_seconds: int) -> JobRecord | None:
        async with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            now = utcnow()
            record.status = "running"
            record.started_at = record.started_at or now
            record.updated_at = now
            record.lease_expires_at = now + timedelta(seconds=lease_seconds)
            record.result = None
            record.error = None
            return record.model_copy(deep=True)

    async def renew_lease(self, job_id: str, *, lease_seconds: int) -> JobRecord | None:
        async with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            if record.status != "running":
                return record.model_copy(deep=True)
            record.lease_expires_at = utcnow() + timedelta(seconds=lease_seconds)
            record.updated_at = utcnow()
            return record.model_copy(deep=True)

    async def mark_succeeded(self, job_id: str, result: Any, *, retention_seconds: int) -> JobRecord | None:
        async with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            now = utcnow()
            record.status = "succeeded"
            record.result = result
            record.error = None
            record.finished_at = now
            record.updated_at = now
            record.lease_expires_at = None
            record.retention_expires_at = now + timedelta(seconds=retention_seconds)
            return record.model_copy(deep=True)

    async def mark_failed(self, job_id: str, error: str, *, retention_seconds: int) -> JobRecord | None:
        async with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            now = utcnow()
            record.status = "failed"
            record.result = None
            record.error = error
            record.finished_at = now
            record.updated_at = now
            record.lease_expires_at = None
            record.retention_expires_at = now + timedelta(seconds=retention_seconds)
            return record.model_copy(deep=True)

    async def reclaim_stale_jobs(self, *, queue_name: QueueName, lease_seconds: int) -> list[str]:
        now = utcnow()
        requeued: list[str] = []
        async with self._lock:
            for record in self._jobs.values():
                if record.queue_name != queue_name:
                    continue
                if record.status != "running" or record.lease_expires_at is None:
                    continue
                if record.lease_expires_at > now:
                    continue
                record.status = "queued"
                record.updated_at = now
                record.started_at = record.started_at
                record.lease_expires_at = None
                requeued.append(record.job_id)
                self._queues[queue_name].put_nowait(record.job_id)
        return requeued

    async def purge_expired_jobs(self) -> list[JobRecord]:
        now = utcnow()
        expired: list[JobRecord] = []
        async with self._lock:
            for job_id, record in list(self._jobs.items()):
                if record.retention_expires_at is None:
                    continue
                if record.retention_expires_at > now:
                    continue
                expired.append(record.model_copy(deep=True))
                self._jobs.pop(job_id, None)
        return expired

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        return None


class RedisJobBackend:
    def __init__(self, redis_client: redis_asyncio.Redis, *, key_prefix: str = "adaptive-learning-ml") -> None:
        self._redis = redis_client
        self._key_prefix = key_prefix

    async def submit(self, record: JobRecord) -> None:
        payload = json.dumps(record.to_storage_payload(), ensure_ascii=False)
        pipeline = self._redis.pipeline()
        pipeline.hset(_job_key(record.job_id), mapping={"data": payload})
        pipeline.rpush(_queue_key(record.queue_name), record.job_id)
        await pipeline.execute()

    async def get(self, job_id: str) -> JobRecord | None:
        raw = await self._redis.hget(_job_key(job_id), "data")
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return JobRecord.from_storage_payload(json.loads(raw))

    async def queue_length(self, queue_name: QueueName) -> int:
        return int(await self._redis.llen(_queue_key(queue_name)))

    async def dequeue(self, queue_name: QueueName, *, timeout: int) -> JobRecord | None:
        item = await self._redis.blpop(_queue_key(queue_name), timeout=timeout)
        if not item:
            return None
        _, job_id = item
        if isinstance(job_id, bytes):
            job_id = job_id.decode("utf-8")
        return await self.get(job_id)

    async def mark_running(self, job_id: str, *, lease_seconds: int) -> JobRecord | None:
        record = await self.get(job_id)
        if record is None:
            return None
        now = utcnow()
        record.status = "running"
        record.started_at = record.started_at or now
        record.updated_at = now
        record.lease_expires_at = now + timedelta(seconds=lease_seconds)
        record.result = None
        record.error = None
        await self._write_record(record)
        return record

    async def renew_lease(self, job_id: str, *, lease_seconds: int) -> JobRecord | None:
        record = await self.get(job_id)
        if record is None:
            return None
        if record.status != "running":
            return record
        record.lease_expires_at = utcnow() + timedelta(seconds=lease_seconds)
        record.updated_at = utcnow()
        await self._write_record(record)
        return record

    async def mark_succeeded(self, job_id: str, result: Any, *, retention_seconds: int) -> JobRecord | None:
        record = await self.get(job_id)
        if record is None:
            return None
        now = utcnow()
        record.status = "succeeded"
        record.result = result
        record.error = None
        record.finished_at = now
        record.updated_at = now
        record.lease_expires_at = None
        record.retention_expires_at = now + timedelta(seconds=retention_seconds)
        await self._write_record(record)
        return record

    async def mark_failed(self, job_id: str, error: str, *, retention_seconds: int) -> JobRecord | None:
        record = await self.get(job_id)
        if record is None:
            return None
        now = utcnow()
        record.status = "failed"
        record.result = None
        record.error = error
        record.finished_at = now
        record.updated_at = now
        record.lease_expires_at = None
        record.retention_expires_at = now + timedelta(seconds=retention_seconds)
        await self._write_record(record)
        return record

    async def reclaim_stale_jobs(self, *, queue_name: QueueName, lease_seconds: int) -> list[str]:
        now = utcnow()
        requeued: list[str] = []
        async for key in self._redis.scan_iter(match=f"adaptive-learning-ml:job:*"):
            raw = await self._redis.hget(key, "data")
            if raw is None:
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            record = JobRecord.from_storage_payload(json.loads(raw))
            if record.queue_name != queue_name:
                continue
            if record.status != "running" or record.lease_expires_at is None:
                continue
            if record.lease_expires_at > now:
                continue
            record.status = "queued"
            record.updated_at = now
            record.lease_expires_at = None
            await self._write_record(record)
            await self._redis.rpush(_queue_key(queue_name), record.job_id)
            requeued.append(record.job_id)
        return requeued

    async def purge_expired_jobs(self) -> list[JobRecord]:
        now = utcnow()
        expired: list[JobRecord] = []
        async for key in self._redis.scan_iter(match="adaptive-learning-ml:job:*"):
            raw = await self._redis.hget(key, "data")
            if raw is None:
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            record = JobRecord.from_storage_payload(json.loads(raw))
            if record.retention_expires_at is None or record.retention_expires_at > now:
                continue
            expired.append(record)
            await self._redis.delete(key)
        return expired

    async def ping(self) -> bool:
        try:
            return bool(await self._redis.ping())
        except Exception:
            return False

    async def close(self) -> None:
        close = getattr(self._redis, "aclose", None) or getattr(self._redis, "close", None)
        if close is None:
            return None
        result = close()
        if inspect.isawaitable(result):
            await result

    async def _write_record(self, record: JobRecord) -> None:
        await self._redis.hset(_job_key(record.job_id), mapping={"data": json.dumps(record.to_storage_payload(), ensure_ascii=False)})


def build_redis_backend(redis_url: str) -> RedisJobBackend:
    client = redis_asyncio.Redis.from_url(redis_url, decode_responses=True)
    return RedisJobBackend(client)


def cleanup_artifacts(record: JobRecord, data_dir: Path) -> None:
    if not record.input_path:
        return
    path = Path(record.input_path)
    try:
        path.relative_to(data_dir)
    except ValueError:
        return
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass
    try:
        parent = path.parent
        if parent.exists() and parent.is_dir():
            parent.rmdir()
    except OSError:
        pass
