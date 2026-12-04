"""Чтение и запись базы и превращение строк в ответы API."""

from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session as Db

from backend.agent.cases import Case, build_cases
from backend.api.db import AnswerRow, SessionRow, SummaryRow
from backend.schemas import AgentAnswer, DetectionLog, Session

ERRORS = ("false_positive", "missed_pii")  # детектор ошибся
VERDICTS = ("true_pii", "false_positive", "missed_pii", "uncertain", "no_issue")


FAIL_OPEN = "fail_open"  # сбой LLM: ответ-заглушка, находка не считается разобранной


def add_session(db: Db, dataset: str, session: Session, log: DetectionLog) -> SessionRow:
    cases = build_cases(log, session)
    kinds = Counter(c.kind for c in cases)
    row = SessionRow(
        id=session.id,
        dataset=dataset,
        session=session.model_dump(mode="json"),
        log=log.model_dump(mode="json"),
        n_entity=kinds["entity"],
        n_rejected=kinds["rejected"],
        n_scan=kinds["scan"],
        case_types=dict(Counter(c.type for c in cases)),
    )
    db.merge(row)
    # связи между таблицами в ORM нет, порядок вставки не гарантирован: сессия должна
    # попасть в базу раньше ответов, иначе PostgreSQL отклонит их по внешнему ключу
    db.flush()
    return row


def add_answer(
    db: Db,
    session_id: str,
    case: Case,
    answer: AgentAnswer | None,
    *,
    source: str,
    model: str,
    telemetry: dict | None = None,
) -> AnswerRow:
    telemetry = telemetry or {}
    row = AnswerRow(
        session_id=session_id,
        case_id=case.id,
        case_kind=case.kind,
        case_type=case.type,
        source=source,
        model=model,
        verdict=answer.verdict.value if answer else "no_issue",
        answer=answer.model_dump(mode="json") if answer else None,
        telemetry=telemetry,
        cost_usd=float(telemetry.get("cost") or 0.0),
        seconds=float(telemetry.get("seconds") or 0.0),
    )
    db.add(row)
    return row


def load(row: SessionRow) -> tuple[Session, DetectionLog]:
    return Session.model_validate(row.session), DetectionLog.model_validate(row.log)


def latest_answers(db: Db, session_ids: list[str]) -> dict[tuple[str, str], AnswerRow]:
    """Текущий ответ по каждой находке — последний записанный."""
    rows = db.scalars(
        select(AnswerRow).where(AnswerRow.session_id.in_(session_ids)).order_by(AnswerRow.id)
    )
    return {(r.session_id, r.case_id): r for r in rows}


def explained_answers(db: Db, session_ids: list[str]) -> dict[tuple[str, str], AnswerRow]:
    """Текущие ответы без сбоев LLM: для счетчиков разобранного, вердиктов и сводки."""
    return {k: r for k, r in latest_answers(db, session_ids).items() if r.source != FAIL_OPEN}


def live_today(db: Db) -> int:
    """Вызовы агента за сутки, включая сбои: упавший вызов тоже мог потратить токены."""
    since = datetime.now(UTC) - timedelta(days=1)
    return db.scalar(
        select(func.count()).where(
            AnswerRow.source.in_(("live", FAIL_OPEN)), AnswerRow.created_at >= since
        )
    )


def answer_view(row: AnswerRow | None) -> dict | None:
    if row is None:
        return None
    return {
        "verdict": row.verdict,
        "answer": row.answer,
        "source": row.source,
        "model": row.model,
        "cost_usd": row.cost_usd,
        "seconds": row.seconds,
        "llm_calls": row.telemetry.get("llm_calls"),
        "created_at": row.created_at.isoformat(),
    }


def case_view(case: Case, answer: AnswerRow | None) -> dict:
    return {
        "id": case.id,
        "kind": case.kind,
        "turn": case.turn,
        "start": case.start,
        "end": case.end,
        "text": case.text,
        "type": case.type,
        "entity_id": case.entity_id,
        "candidates": [c.model_dump(mode="json") for c in case.candidates],
        "result": answer_view(answer),
    }


def session_list(
    db: Db,
    *,
    dataset: str | None = None,
    has: str | None = None,
    query: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict:
    stmt = select(SessionRow).order_by(SessionRow.dataset, SessionRow.id)
    if dataset:
        stmt = stmt.where(SessionRow.dataset == dataset)
    rows = list(db.scalars(stmt))
    answers = latest_answers(db, [r.id for r in rows])
    by_session: dict[str, Counter] = {r.id: Counter() for r in rows}
    failed: Counter = Counter()  # сбой LLM: не разобрано, но нужен человек
    for (sid, _), a in answers.items():
        if a.source == FAIL_OPEN:
            failed[sid] += 1
        else:
            by_session[sid][a.verdict] += 1
    items = []
    for r in rows:
        verdicts = by_session[r.id]
        cases = r.n_entity + r.n_rejected + r.n_scan
        explained = sum(verdicts.values())
        if has == "errors" and not any(verdicts[v] for v in ERRORS):
            continue
        if has == "uncertain" and not (verdicts[has] or failed[r.id]):
            continue
        if has in VERDICTS and has != "uncertain" and not verdicts[has]:
            continue
        if has == "unexplained" and explained >= cases:
            continue
        preview = " ".join(m["text"] for m in r.session["messages"])
        if query and query.lower() not in (r.id + " " + preview).lower():
            continue
        items.append(
            {
                "id": r.id,
                "dataset": r.dataset,
                "turns": len(r.session["messages"]),
                "preview": preview[:160],
                "cases": {"entity": r.n_entity, "rejected": r.n_rejected, "scan": r.n_scan},
                "explained": explained,
                "verdicts": dict(verdicts),
                "failed": failed[r.id],
            }
        )
    return {"total": len(items), "items": items[offset : offset + limit]}


def session_detail(db: Db, row: SessionRow) -> dict:
    session, log = load(row)
    answers = latest_answers(db, [row.id])
    cases = build_cases(log, session)
    return {
        "id": row.id,
        "dataset": row.dataset,
        "messages": [m.model_dump(mode="json") for m in session.messages],
        "detector": {
            "profile": log.profile,
            "model": log.model.model_dump(mode="json"),
            "rules": [r.model_dump(mode="json") for r in log.rules],
        },
        "cases": [case_view(c, answers.get((row.id, c.id))) for c in cases],
    }


def datasets(db: Db) -> list[dict]:
    counts = db.execute(select(SessionRow.dataset, func.count()).group_by(SessionRow.dataset)).all()
    return [{"name": name, "sessions": n} for name, n in sorted(counts)]


def stats(db: Db, dataset: str | None = None) -> dict:
    """Находки по типам: сколько всего, сколько разобрано и с каким вердиктом.

    По каждому типу cases = сумма вердиктов + unexplained, так что строки складываются в итог.
    """
    stmt = select(SessionRow)
    if dataset:
        stmt = stmt.where(SessionRow.dataset == dataset)
    rows = list(db.scalars(stmt))
    answers = explained_answers(db, [r.id for r in rows])
    cases: Counter = Counter()
    for r in rows:
        cases.update(r.case_types or {})
    by_type: dict[str, Counter] = {t: Counter() for t in cases}
    for a in answers.values():
        by_type.setdefault(a.case_type or "?", Counter())[a.verdict] += 1
    types = []
    for t, verdicts in by_type.items():
        explained = sum(verdicts.values())
        types.append(
            {
                "type": t,
                "cases": max(cases[t], explained),
                "explained": explained,
                "unexplained": max(cases[t] - explained, 0),
                "errors": sum(verdicts[v] for v in ERRORS),
                "verdicts": dict(verdicts),
            }
        )
    types.sort(key=lambda x: (-x["errors"], -x["cases"], x["type"]))
    return {
        "sessions": len(rows),
        "cases": sum(r.n_entity + r.n_rejected + r.n_scan for r in rows),
        "explained": len(answers),
        "verdicts": dict(Counter(a.verdict for a in answers.values())),
        "by_type": types,
    }


def save_summary(db: Db, session_ids: list[str], summary: dict) -> SummaryRow:
    row = SummaryRow(session_ids=session_ids, summary=summary)
    db.add(row)
    db.flush()
    return row


def telemetry_dict(telemetry) -> dict:
    return asdict(telemetry)
