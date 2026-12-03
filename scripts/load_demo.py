"""Демо-данные в базу сервиса: логи детектора и уже посчитанные ответы агента — без вызовов LLM.

    uv run python -m scripts.load_demo --reset   # база заново
    uv run python -m scripts.load_demo           # дозагрузка: новые сессии и ответы, живые разборы целы

Наборы: свои сценарии, спорные, hidden-v1 — целиком; pii-bench и redmadrobot — только сессии, по которым
есть ответы агента (иначе тысячи неразобранных текстов). Ответы — основной агент (qwen3.8-27b, харнесс):
выборка pii-bench и redmadrobot из итерации 7 — промпт v1, сценарии и спорные из 7b — v2, плюс доразбор итерации 10 (scripts.fill_demo, runs/iter10-fill); находки
без ответа разбираются в сервисе кнопкой «Объясни».
"""

import argparse
import json
import sys
from pathlib import Path

from sqlalchemy import select

from backend.agent.cases import build_cases
from backend.api import store
from backend.api.app import Settings
from backend.api.db import AnswerRow, Base, SessionRow, init_db, make_engine
from backend.schemas import AgentAnswer, DetectionLog, Session

# набор: (лог детектора, ответы агента или None, грузить только сессии с ответами)
DEMO = {
    "scenarios": (
        "runs/detector/scenarios-v1.jsonl",
        "runs/iter7b-scenarios/qwen3.8-27b__harness.jsonl",
        False,
    ),
    "ambiguous": (
        "runs/detector/ambiguous-v1.jsonl",
        "runs/iter7-ambiguous/qwen3.8-27b__harness.jsonl",
        False,
    ),
    "hidden": ("runs/detector/hidden-v1.jsonl", None, False),
    "pii-bench": (
        "runs/detector/pii-bench.jsonl",
        "runs/iter7-domain/qwen3.8-27b__harness.jsonl",
        True,
    ),
    "redmadrobot": (
        "runs/detector/redmadrobot.jsonl",
        "runs/iter7-redmadrobot/qwen3.8-27b__harness.jsonl",
        True,
    ),
}
FILL = Path("runs/iter10-fill")  # доразбор: <набор>.jsonl, тот же формат ответов


def read_answers(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    return {r["case_id"]: r for r in rows if r.get("got") != "ошибка"}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reset", action="store_true", help="очистить базу перед загрузкой")
    parser.add_argument("--only", nargs="*", choices=sorted(DEMO), help="только эти наборы")
    args = parser.parse_args()

    engine = make_engine(Settings.from_env().database_url)
    if args.reset:
        Base.metadata.drop_all(engine)
    make_db = init_db(engine)
    for dataset, (logs, answers_path, only_answered) in DEMO.items():
        if args.only and dataset not in args.only:
            continue
        answers = read_answers(Path(answers_path)) if answers_path else {}
        sampled = set(answers)  # сессии отбираются по исходным ответам, доразбор их не расширяет
        answers |= read_answers(FILL / f"{dataset}.jsonl")
        model = "qwen3.8-27b"  # основной агент; промпт v1 в итерации 7, v2 в 7b и в доразборе
        sessions = n_answers = 0
        with make_db() as db:
            # без --reset ничего не перезаписываем: ответ сервиса новее демо и должен остаться текущим
            known = set(db.scalars(select(SessionRow.id)))
            answered = set(db.scalars(select(AnswerRow.case_id)))
            for line in Path(logs).read_text("utf-8").splitlines():
                record = json.loads(line)
                session = Session.model_validate(record["session"])
                log = DetectionLog.model_validate(record["log"])
                cases = {c.id: c for c in build_cases(log, session)}
                mine = {
                    cid: r for cid, r in answers.items() if cid in cases and cid not in answered
                }
                if only_answered and not sampled & cases.keys():
                    continue
                if session.id not in known:
                    store.add_session(db, dataset, session, log)
                    sessions += 1
                for cid, r in mine.items():
                    answer = AgentAnswer.model_validate(r["answer"]) if r.get("answer") else None
                    store.add_answer(
                        db,
                        session.id,
                        cases[cid],
                        answer,
                        source="demo",
                        model=model,
                        telemetry=r.get("telemetry") or {},
                    )
                    n_answers += 1
            db.commit()
        print(f"{dataset}: новых сессий {sessions}, ответов агента {n_answers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
