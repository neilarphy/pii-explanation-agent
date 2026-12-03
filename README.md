# pii-explanation-agent

## Структура

```
backend/
  api/          — эндпоинты FastAPI                                        (общее)
  schemas/      — общий формат: сессия, сработка, вердикт, сводка          (все)
  detectors/    — regex, NER, пороги, запись лога                          (Детекторы и модели)
  agent/        — промпты, инструменты, вердикт, сводка, рекомендации      (Агент)
  configs/      — паттерны, пороги, белый список                           (Детекторы и модели)
evaluation/     — метрики, простые правила, калибровка                     (Данные и оценка)
data/           — raw/ не в git, наши примеры и разметка                   (Данные и оценка)
serving/        — локальная LLM                                            (Детекторы и модели)
frontend/       — интерфейс под HiveTrace                                  (фронтенд)
scripts/        — скрипты скачивания данных и запуска оценки               (общее)
docs/           — примеры JSON, слайды, статья                             (все)
tests/          — тесты, запускаются в CI
```

Код запускается из корня репозитория: `uv run python -m backend.agent.<модуль>`.

## Разработка

Нужен [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync                          # окружение и зависимости
uv run pre-commit install        # хуки перед каждым коммитом
uv run pre-commit run --all-files  # прогнать хуки вручную
uv run pytest                    # тесты
```

Без дополнительных зависимостей детектора pytest пропускает тесты, которым нужны
FastAPI, HTTPX или Pydantic. Для полного CPU-прогона:

```bash
uv pip install --python .venv/bin/python -r backend/detectors/requirements-cpu.lock
uv run --no-sync pytest
```

`--no-sync` сохраняет установленные отдельно зависимости сервиса. Подробности запуска
сервиса и GPU-тестов — в [backend/detectors/README.md](backend/detectors/README.md).

Что проверяется перед коммитом и в CI на каждом PR:

- `ruff check` и `ruff format` — стиль и типовые ошибки в коде и ноутбуках;
- валидность YAML, TOML и JSON, пробелы в концах строк, переводы строк LF;
- файлы больше 1 МБ — датасеты не коммитим, а скачиваем скриптом;
- `gitleaks` — ключи API и токены не должны попасть в репозиторий, держим их в `.env`.

Зависимость добавляется через `uv add <пакет>` (или `uv add --dev <пакет>` для инструментов), `uv.lock` коммитим вместе с `pyproject.toml`.

## Сервис локально

API и фронт — один процесс; база по умолчанию SQLite в `runs/service.db`, на сервере — PostgreSQL
(`DATABASE_URL`). Ключ LLM — в `.env` (`LLM_API_KEY`, `LLM_MODEL`), он нужен только для кнопки «Объяснить».

```bash
cd frontend && npm install && npm run build && cd ..   # фронт в frontend/dist
uv run python -m scripts.load_demo --reset             # логи детектора и готовые ответы агента из runs/
ALLOW_NO_TOKEN=1 uv run uvicorn backend.api.app:app --port 8100   # локально без токена: http://localhost:8100, API: /api/docs
```

Ответы агента для демо лежат в `runs/` в репозитории. Логи детектора (`runs/detector/`) в git не входят — это
тексты датасетов: их дает `scripts/run_detector.py` (нужна GPU), на сервер их копируем готовыми.

Для разработки фронта: `cd frontend && npm run dev` (http://localhost:5173, API проксируется на 8100).
Переменные: `EXPLAIN_DAILY_LIMIT` — живых разборов LLM за сутки (по умолчанию 300), `ACCESS_TOKEN` —
API требует заголовок `X-Access-Token`, фронт спрашивает токен при первом входе; без токена сервис не
стартует (локально — `ALLOW_NO_TOKEN=1`). `LLM_TIMEOUT` (300 с) и `LLM_MAX_TOKENS` (24 000) — лимиты одного
вызова LLM в сервисе. Сбой LLM не теряет находку: она уходит человеку как возможные ПДн и не считается
разобранной, следующий «Объяснить» зовет агента снова. На сервер: `docker compose up -d --build`
(`Dockerfile`, `docker-compose.yml`; детектор в compose не входит — логи готовые).
