"""Сервис: сессии с логами детектора, «Объясни» по находке, сводка по N сессиям.

    uv run uvicorn backend.api.app:app --port 8100          # API и собранный фронт
    uv run python -m scripts.load_demo                       # демо-данные в базу

Переменные окружения: DATABASE_URL (по умолчанию SQLite в runs/service.db), EXPLAIN_DAILY_LIMIT
(живых разборов LLM за сутки, по умолчанию 300), ACCESS_TOKEN (API только с заголовком
X-Access-Token; без него сервис не стартует, кроме ALLOW_NO_TOKEN=1 для локальной разработки),
LLM_TIMEOUT (секунд на вызов, 300), LLM_MAX_TOKENS (24000), LLM_API_KEY / LLM_MODEL — как у агента.

Сбой LLM: находка уходит человеку как возможные ПДн (fail-open), ответ хранится с source="fail_open"
и не считается разобранным: следующий «Объясни» снова зовет агента.
"""

import hmac
import json
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session as Db

from backend.agent.agent import fail_open, failure_reason
from backend.agent.cases import Case, build_cases
from backend.agent.llm import load_env_file
from backend.agent.summary import Finding, build_summary
from backend.api import store
from backend.api.db import SessionRow, SummaryRow, init_db, make_engine
from backend.schemas import AgentAnswer, DetectionLog, Session

ROOT = Path(__file__).resolve().parents[2]
METRICS = Path(__file__).with_name("metrics.json")

Explain = Callable[[Case, Session, DetectionLog], tuple[AgentAnswer | None, dict]]


@dataclass(frozen=True)
class Settings:
    database_url: str = f"sqlite:///{ROOT / 'runs' / 'service.db'}"
    daily_limit: int = 300
    access_token: str | None = None
    frontend: Path = ROOT / "frontend" / "dist"
    # без токена API открыт всем и тратит лимит LLM: так можно только локально и в тестах
    allow_no_token: bool = True
    llm_timeout: float = 300.0  # дольше самого долгого вызова в прогонах (206 с)
    llm_max_retries: int = 1
    llm_max_tokens: int = 24_000  # выше самого длинного ответа в прогонах (20 тыс.)

    @classmethod
    def from_env(cls) -> "Settings":
        load_env_file()
        return cls(
            database_url=os.environ.get("DATABASE_URL", cls.database_url),
            daily_limit=int(os.environ.get("EXPLAIN_DAILY_LIMIT", cls.daily_limit)),
            access_token=os.environ.get("ACCESS_TOKEN") or None,
            allow_no_token=os.environ.get("ALLOW_NO_TOKEN") == "1",
            llm_timeout=float(os.environ.get("LLM_TIMEOUT", cls.llm_timeout)),
            llm_max_tokens=int(os.environ.get("LLM_MAX_TOKENS", cls.llm_max_tokens)),
        )


class HarnessExplainer:
    """Агент итераций 5–8 (харнесс, промпт v2) с fail-open; LLM поднимается при первом вызове.

    Сбой LLM — ответ fail-open и {"failed": True} в телеметрии: сервис не считает его разобранным.
    """

    def __init__(self, model: str | None = None, settings: Settings | None = None):
        self.model = model or os.environ.get("LLM_MODEL", "")
        self.settings = settings or Settings()
        self._harness = None
        self._lock = threading.Lock()

    def __call__(self, case: Case, session: Session, log: DetectionLog):
        with self._lock:
            if self._harness is None:
                from backend.agent.harness import Harness
                from backend.agent.llm import chat_from_env

                self._harness = Harness(
                    chat_from_env(
                        self.model or None,
                        timeout=self.settings.llm_timeout,
                        max_retries=self.settings.llm_max_retries,
                        max_tokens=self.settings.llm_max_tokens,
                    )
                )
        try:
            answer, telemetry = self._harness.explain(case, session, log)
        except Exception as exc:
            return fail_open(case, failure_reason(exc)), {"failed": True}
        return answer, store.telemetry_dict(telemetry)


class NewSession(BaseModel):
    dataset: str = "api"
    session: Session
    log: DetectionLog


class SummaryRequest(BaseModel):
    session_ids: list[str] = []
    dataset: str | None = None


def create_app(settings: Settings | None = None, explain: Explain | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    if not settings.access_token and not settings.allow_no_token:
        raise RuntimeError(
            "ACCESS_TOKEN не задан: без него API открыт всем и тратит лимит LLM. "
            "Для локальной разработки — ALLOW_NO_TOKEN=1"
        )
    if settings.database_url.startswith("sqlite:///"):
        Path(settings.database_url.removeprefix("sqlite:///")).parent.mkdir(exist_ok=True)
    make_db = init_db(make_engine(settings.database_url))
    explainer = explain or HarnessExplainer(settings=settings)
    model_name = getattr(explainer, "model", "") or "test"
    app = FastAPI(
        title="PII explanation agent", docs_url="/api/docs", openapi_url="/api/openapi.json"
    )

    def db():
        with make_db() as session:
            yield session

    DbDep = Annotated[Db, Depends(db)]

    @app.middleware("http")
    async def token(request: Request, call_next):
        if (
            settings.access_token
            and request.url.path.startswith("/api/")
            and request.url.path != "/api/health"
            and not hmac.compare_digest(
                request.headers.get("x-access-token", "").encode(), settings.access_token.encode()
            )
        ):
            return JSONResponse({"detail": "нужен токен доступа"}, status_code=401)
        return await call_next(request)

    def session_or_404(db_: Db, session_id: str) -> SessionRow:
        row = db_.get(SessionRow, session_id)
        if row is None:
            raise HTTPException(404, f"сессии {session_id} нет")
        return row

    @app.get("/api/health")
    def health(db_: DbDep):
        return {
            "ok": True,
            "live_today": store.live_today(db_),
            "daily_limit": settings.daily_limit,
        }

    @app.get("/api/datasets")
    def get_datasets(db_: DbDep):
        return store.datasets(db_)

    @app.get("/api/stats")
    def get_stats(db_: DbDep, dataset: str | None = None):
        return store.stats(db_, dataset)

    @app.get("/api/sessions")
    def get_sessions(
        db_: DbDep,
        dataset: str | None = None,
        has: str | None = None,
        q: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ):
        return store.session_list(
            db_, dataset=dataset, has=has, query=q, limit=min(limit, 200), offset=offset
        )

    @app.post("/api/sessions", status_code=201)
    def post_session(body: NewSession, db_: DbDep):
        if body.log.session_id != body.session.id:
            raise HTTPException(422, "log.session_id не совпадает с session.id")
        store.add_session(db_, body.dataset, body.session, body.log)
        db_.commit()
        return store.session_detail(db_, session_or_404(db_, body.session.id))

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str, db_: DbDep):
        return store.session_detail(db_, session_or_404(db_, session_id))

    @app.post("/api/sessions/{session_id}/cases/{case_id}/explain")
    def explain_case(session_id: str, case_id: str, db_: DbDep, force: bool = False):
        row = session_or_404(db_, session_id)
        session, log = store.load(row)
        case = next((c for c in build_cases(log, session) if c.id == case_id), None)
        if case is None:
            raise HTTPException(404, f"находки {case_id} нет")
        current = store.latest_answers(db_, [session_id]).get((session_id, case_id))
        if current is not None and current.source != store.FAIL_OPEN and not force:
            return store.case_view(case, current)
        if store.live_today(db_) >= settings.daily_limit:
            raise HTTPException(429, f"лимит разборов на сутки ({settings.daily_limit}) исчерпан")
        answer, telemetry = explainer(case, session, log)
        source = store.FAIL_OPEN if telemetry.get("failed") else "live"
        saved = store.add_answer(
            db_, session_id, case, answer, source=source, model=model_name, telemetry=telemetry
        )
        db_.commit()
        return store.case_view(case, saved)

    @app.post("/api/summary", status_code=201)
    def post_summary(body: SummaryRequest, db_: DbDep):
        ids = list(body.session_ids)
        if body.dataset:
            ids += [
                r.id for r in db_.query(SessionRow.id).filter(SessionRow.dataset == body.dataset)
            ]
        ids = list(dict.fromkeys(ids))
        if not ids:
            raise HTTPException(422, "нужны session_ids или dataset")
        # Сбой LLM в сводку попадает: его ответ «не уверен», и находка уходит в список для человека.
        # Разобранной она не считается.
        answers = store.latest_answers(db_, ids)
        findings, explained = [], 0
        for sid in ids:
            row = session_or_404(db_, sid)
            session, log = store.load(row)
            for case in build_cases(log, session):
                a = answers.get((sid, case.id))
                if a is not None:
                    answer = AgentAnswer.model_validate(a.answer) if a.answer else None
                    findings.append(Finding(sid, case, answer))
                    explained += a.source != store.FAIL_OPEN
        summary = build_summary(findings).model_dump(mode="json")
        saved = store.save_summary(db_, ids, summary)
        db_.commit()
        return {"id": saved.id, "explained": explained, **summary}

    # .md — раньше JSON: иначе «3.md» попадет в маршрут с числовым id и упадет на проверке типа
    @app.get("/api/summary/{summary_id}.md", response_class=PlainTextResponse)
    def get_summary_md(summary_id: int, db_: DbDep):
        row = db_.get(SummaryRow, summary_id)
        if row is None:
            raise HTTPException(404, "сводки нет")
        return PlainTextResponse(
            row.summary["markdown"],
            headers={"Content-Disposition": f'attachment; filename="summary-{row.id}.md"'},
        )

    @app.get("/api/summary/{summary_id}")
    def get_summary(summary_id: int, db_: DbDep):
        row = db_.get(SummaryRow, summary_id)
        if row is None:
            raise HTTPException(404, "сводки нет")
        return {"id": row.id, **row.summary}

    @app.get("/api/metrics")
    def get_metrics():
        return json.loads(METRICS.read_text("utf-8")) if METRICS.exists() else {}

    _mount_frontend(app, settings.frontend)
    app.state.sessionmaker = make_db
    return app


def _mount_frontend(app: FastAPI, dist: Path) -> None:
    """Собранный фронт: файлы как есть, остальные пути — index.html (маршруты на клиенте)."""
    if not (dist / "index.html").exists():
        return
    if (dist / "assets").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        file = (dist / path).resolve()
        if path and file.is_file() and dist.resolve() in file.parents:
            return FileResponse(file)
        return FileResponse(dist / "index.html")


def __getattr__(name: str):
    # `uvicorn backend.api.app:app` — приложение создается при первом обращении, не при импорте в тестах
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
