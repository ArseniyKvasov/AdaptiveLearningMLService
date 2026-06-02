# Adaptive Learning ML Service

Продакшен-ориентированный FastAPI-сервис для учебных сценариев:

- транскрибация аудио-чанков
- анализ чанков
- генерация конспекта урока
- генерация тестов
- агрегированный анализ речи преподавателя
- генерация практического конспекта
- проверка открытых ответов

## Что входит

- Строгий v1 job envelope
- Очередь задач на Redis
- `GET /health` для проверки готовности
- `GET /tasks/{job_id}` для polling
- Авторизация по `X-API-Key` для всех защищённых endpoint-ов

Полный API-контракт описан в [API.md](./API.md).

## Требования

- Python 3.11+
- Redis 7+
- `ffmpeg` для локальной транскрибации
- Google API key для задач генерации
- `TRANSCRIPTION_MODE` задаёт формат транскрибации: `local` или `groq`
- Если `TRANSCRIPTION_MODE=groq`, нужен `GROQ_API_KEY`
- Если `TRANSCRIPTION_MODE=local`, используется `whisper-large-v3-turbo`

## Переменные окружения

Создайте файл `.env` в корне проекта:

```env
API_KEY=your_service_api_key
GEMINI_API_KEY=your_google_api_key
REDIS_URL=redis://localhost:6379/0
DATA_DIR=./data
PORT=8093
TRANSCRIPTION_MODE=local
GEMMA_MODELS=gemma-4-26b,gemma-4-31b
LOCAL_WHISPER_MODEL=whisper-large-v3-turbo
LOCAL_WHISPER_DEVICE=auto
LOCAL_WHISPER_COMPUTE_TYPE=auto
TRANSCRIBE_WORKERS=2
ANALYSIS_WORKERS=4
QUEUE_LEASE_SECONDS=1800
JOB_TTL_SECONDS=86400
MAX_QUEUE_DEPTH=1000
```

Если нужен Groq API для транскрибации, установите:

```env
GROQ_API_KEY=your_groq_api_key
TRANSCRIPTION_MODE=groq
```

Если используется локальная транскрибация, оставьте:

```env
TRANSCRIPTION_MODE=local
LOCAL_WHISPER_MODEL=whisper-large-v3-turbo
```

## Локальный запуск

### 1. Создать виртуальное окружение

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Установить зависимости

```bash
pip install -r requirements.txt
```

### 3. Убедиться, что Redis запущен

Сервис ожидает доступный Redis по адресу из `REDIS_URL`.

### 4. Запустить приложение

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Запуск через Docker

В репозитории есть `docker-compose.yml`, который поднимает и Redis, и ML-сервис.

```bash
docker compose up --build
```

Внешний порт контейнера на хосте задаётся через `PORT` в `.env` или `.env.example`:

```env
PORT=8093
```

По умолчанию:

- ML-сервис доступен на `http://localhost:8093` если `PORT=8093`
- Redis доступен на `localhost:6379`

## Запуск через nginx

В папке [`deployment`](./deployment) лежит готовая конфигурация nginx: [`deployment/nginx.conf`](./deployment/nginx.conf).

Конфигурация рассчитана на проксирование к backend-сервису `ml-service:8000`, поэтому nginx должен быть запущен в той же Docker-сети, что и сервис из `docker-compose.yml`.

### Вариант через Docker

1. Поднимите backend и Redis:

```bash
docker compose up -d redis ml-service
```

2. Узнайте имя compose-сети:

```bash
docker network ls
```

Обычно это сеть вида `<project>_default`.

3. Запустите nginx в той же сети:

```bash
docker run --rm \
  --name adaptivelearningml-nginx \
  --network adaptivelearningml_default \
  -p 80:80 \
  -v "$PWD/deployment/nginx.conf:/etc/nginx/nginx.conf:ro" \
  nginx:1.27-alpine
```

Если у проекта другое имя сети, замените `adaptivelearningml_default` на актуальное значение.

### Что делает nginx

- принимает HTTP-запросы на `80` порт
- проксирует `GET /health` и все остальные endpoint-ы в FastAPI backend
- ограничивает размер тела запроса до `50m`
- увеличивает таймауты для долгих операций транскрибации

## Проверка health

```bash
curl http://localhost:8000/health
```

`/health` не требует `X-API-Key`.

## Авторизация

Все endpoint-ы, кроме `/health`, требуют заголовок:

```http
X-API-Key: your_service_api_key
```

## Запуск тестов

```bash
pytest -q
```

## Структура проекта

- `app/main.py` - FastAPI routes и wiring зависимостей
- `app/runtime.py` - orchestration очереди и выполнение задач
- `app/providers.py` - провайдеры транскрибации и генерации
- `app/prompts.py` - шаблоны промптов
- `app/schemas.py` - модели запросов и ответов
- `app/storage.py` - Redis backend и хранение job-ов
- `API.md` - контракт API
