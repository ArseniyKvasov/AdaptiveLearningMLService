# Контракт API

В этом документе описан v1 API сервиса Adaptive Learning ML Service.

## Общие правила

- Все защищённые endpoint-ы требуют `X-API-Key`.
- `GET /health` доступен без авторизации.
- Все задачи используют одинаковый job envelope.
- `schema_version` всегда равен `"v1"`.
- `task_type` должен совпадать с названием endpoint-а без ведущего `/`.
- `status` может быть только одним из: `queued`, `running`, `succeeded`, `failed`.
- Если `status` равен `queued` или `running`, поле `result` должно быть `null`.
- Если `status` равен `succeeded`, поле `result` обязательно.
- Если `status` равен `failed`, поле `error` обязательно.

## Job envelope

```json
{
  "schema_version": "v1",
  "task_type": "transcribe-chunk",
  "job_id": "job_123",
  "status": "queued",
  "result": null,
  "error": null
}
```

## `GET /health`

Возвращает статус готовности сервиса и провайдеров.

### Ответ

```json
{
  "ok": true,
  "service": "adaptive-learning-ml-service",
  "version": "v1",
  "redis_ok": true,
  "google_ok": true,
  "transcription_ok": true,
  "transcription_mode": "local"
}
```

## `GET /tasks/{job_id}`

Возвращает текущий job envelope для задачи в состоянии queued, running, succeeded или failed.

### Ответ

Тот же envelope, что указан выше.

---

## `POST /transcribe-chunk`

Принимает аудио-чанк и ставит задачу на транскрибацию.

### Запрос

`multipart/form-data`

- `audio_file`: файл
- `chunk_id`: строка, приводимая к integer
- `start_ms`: строка, приводимая к integer
- `end_ms`: строка, приводимая к integer

### Ответ

Возвращает job envelope со `status = "queued"`.

### Финальный результат

```json
{
  "transcript": [
    { "start_ms": 0, "text": "..." }
  ]
}
```

---

## `POST /chunk-analyze`

Анализирует один transcript chunk.

### Запрос

```json
{
  "chunk_id": 0,
  "start_time": "00:00:00",
  "end_time": "00:08:00",
  "start_ms": 0,
  "end_ms": 480000,
  "transcript": [
    { "start_ms": 0, "text": "..." }
  ]
}
```

### Ответ

Job envelope.

### Финальный результат

```json
{
  "chunk_id": 0,
  "key_points": ["...", "..."]
}
```

Ограничения:

- `chunk_id` обязателен
- `key_points` должен быть непустым массивом

---

## `POST /teacher-analysis-aggregate`

Агрегирует chunk-level анализы в единый анализ речи преподавателя.

### Запрос

```json
{
  "chunk_analyses": [
    {
      "chunk_id": 0,
      "key_points": ["...", "..."]
    }
  ]
}
```

### Ответ

Job envelope.

### Финальный результат

```json
{
  "speech_analysis": {
    "lesson_format": "...",
    "audience_engagement": "...",
    "lesson_structure": "...",
    "material_explanation": "...",
    "teacher_recommendation": "...",
    "flags": "..."
  }
}
```

---

## `POST /lesson-summary`

Создаёт структурированный конспект урока.

### Запрос

```json
{
  "topic_hint": "",
  "key_points": ["...", "..."]
}
```

### Ответ

Job envelope.

### Финальный результат

```json
{
  "summary": [
    {
      "subtopic": "Тема 1",
      "content": "Markdown content with \\n, lists, tables and LaTeX"
    }
  ]
}
```

Ограничения:

- `summary` должен быть непустым массивом
- каждый элемент должен содержать `subtopic` и `content`

---

## `POST /quiz`

Генерирует тест на основе конспекта урока.

### Запрос

```json
{
  "summary": [
    { "subtopic": "Тема 1", "content": "..." }
  ],
  "mcq_count": 5,
  "open_count": 2
}
```

### Ответ

Job envelope.

### Финальный результат

```json
{
  "quiz": [
    {
      "question_id": 1,
      "question_type": "multiple_choice",
      "question_text": "...",
      "options": ["A", "B", "C", "D"],
      "correct_answer": 2,
      "explanation": "...",
      "subtopic": "..."
    },
    {
      "question_id": 2,
      "question_type": "open_ended",
      "question_text": "...",
      "options": null,
      "correct_answer": "...",
      "explanation": "...",
      "subtopic": "..."
    }
  ]
}
```

Ограничения:

- `multiple_choice.options` должен содержать минимум 2 элемента
- `multiple_choice.correct_answer` — индекс с нуля
- `open_ended.correct_answer` — строка

---

## `POST /practice-summary`

Создаёт практический конспект для слабых подтем.

### Запрос

```json
{
  "weak_subtopics": ["Тема 1", "Тема 2"],
  "summary": [
    { "subtopic": "Тема 1", "content": "..." }
  ],
  "quiz": [],
  "transcript": []
}
```

### Ответ

Job envelope.

### Финальный результат

```json
{
  "summary": [
    { "subtopic": "Тема", "content": "..." }
  ]
}
```

---

## `POST /grade-open-answers`

Оценивает открытые ответы студентов.

### Запрос

```json
{
  "answers": [
    {
      "question_id": "q1",
      "question_text": "...",
      "correct_answer": "...",
      "student_answer": "..."
    }
  ]
}
```

### Ответ

Job envelope.

### Финальный результат

```json
{
  "scores": [
    { "question_id": "q1", "score": 1 }
  ]
}
```

Ограничения:

- `score` может быть только `0` или `1`
- `question_id` сохраняется из входных данных

---

## Ошибки

- Ошибки валидации возвращают `422`
- Ошибки авторизации возвращают `401`
- Неизвестные job-ы возвращают `404`
- Проблемы очереди или backend-а возвращают `503`

