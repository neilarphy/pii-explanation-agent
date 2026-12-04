"""База сервиса: сессии с логами детектора, ответы агента, сводки.

Локально — SQLite (`runs/service.db`), на сервере — PostgreSQL: меняется только `DATABASE_URL`.
Сессия и лог хранятся JSON в формате `backend/schemas`; находки не хранятся — их каждый раз строит
`build_cases`, чтобы сервис и оценка видели одно и то же.
"""

from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class SessionRow(Base):
    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    dataset: Mapped[str] = mapped_column(String, index=True)
    session: Mapped[dict] = mapped_column(JSON)
    log: Mapped[dict] = mapped_column(JSON)
    # счетчики находок — для списка и фильтров без пересчета на каждый запрос
    n_entity: Mapped[int] = mapped_column(Integer, default=0)
    n_rejected: Mapped[int] = mapped_column(Integer, default=0)
    n_scan: Mapped[int] = mapped_column(Integer, default=0)
    case_types: Mapped[dict] = mapped_column(JSON, default=dict)  # {тип: находок}
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class AnswerRow(Base):
    """Ответ агента по находке. Текущий — последний; старые остаются для истории."""

    __tablename__ = "answers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id"), index=True)
    case_id: Mapped[str] = mapped_column(String, index=True)
    case_kind: Mapped[str] = mapped_column(String, default="")  # entity / rejected / scan
    case_type: Mapped[str] = mapped_column(String, default="", index=True)  # тип детектора
    source: Mapped[str] = mapped_column(String)  # demo — из сохраненных прогонов, live — из сервиса
    model: Mapped[str] = mapped_column(String)
    verdict: Mapped[str] = mapped_column(String, index=True)  # в т.ч. no_issue
    answer: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # None — no_issue
    telemetry: Mapped[dict] = mapped_column(JSON, default=dict)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    seconds: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class SummaryRow(Base):
    __tablename__ = "summaries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_ids: Mapped[list] = mapped_column(JSON)
    summary: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        # один файл и потоки FastAPI: соединение не привязываем к потоку
        engine = create_engine(url, connect_args={"check_same_thread": False})
        # SQLite по умолчанию не проверяет внешние ключи; включаем, чтобы вести себя как PostgreSQL
        event.listen(engine, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys=ON"))
        return engine
    return create_engine(url, pool_pre_ping=True)


def init_db(engine: Engine) -> sessionmaker:
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)
