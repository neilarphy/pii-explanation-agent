"""Доразбор демо: агент на находках демо-сессий, у которых еще нет ответа.

    uv run python -m scripts.fill_demo --limit 30            # пилот: 30 находок
    uv run python -m scripts.fill_demo --max-caps 4500000    # остальное, с потолком расхода

Сессии те же, что грузит load_demo. Каждый ответ сразу дописывается в runs/iter10-fill/<набор>.jsonl,
поэтому упавший прогон продолжается с места: уже разобранные находки не запускаются повторно (кроме
ответов «ошибка»). После прогона — `uv run python -m scripts.load_demo --reset`, он подхватит эти файлы.
"""

import argparse
import random
import sys
from pathlib import Path

from backend.agent.cases import build_cases
from evaluation.metrics import expected
from scripts.evaluate import load_records, make_agent, run_agent
from scripts.load_demo import DEMO, FILL, read_answers

CAPS_PER_USD = 700_000
MODEL = "qwen3.8-27b"  # основной агент, как в прогонах итерации 7 и в сервисе


def unanswered(dataset: str) -> list:
    logs, answers_path, only_answered = DEMO[dataset]
    old = read_answers(Path(answers_path)) if answers_path else {}
    done = read_answers(FILL / f"{dataset}.jsonl")
    picked = []
    for domain, session, log, gold in load_records(Path(logs)):
        cases = build_cases(log, session)
        if only_answered and not any(c.id in old for c in cases):
            continue
        for case in cases:
            if case.id not in old and case.id not in done:
                verdict, category = expected(case, gold)
                picked.append((verdict, category, domain, session, log, case))
    return picked


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", choices=sorted(DEMO), help="только эти наборы")
    parser.add_argument("--limit", type=int, default=0, help="не больше N находок (пилот)")
    parser.add_argument("--max-caps", type=int, default=0, help="потолок расхода в капсах")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="только посчитать находки")
    args = parser.parse_args()

    FILL.mkdir(parents=True, exist_ok=True)
    todo = {d: unanswered(d) for d in DEMO if not args.only or d in args.only}
    for d, items in todo.items():
        print(f"{d}: без ответа {len(items)}")
    if args.dry_run:
        return 0

    explain = make_agent("harness", MODEL)
    budget = args.max_caps / CAPS_PER_USD
    left = args.limit
    for dataset, items in todo.items():
        if args.limit:
            if left <= 0:
                break
            # пилот — случайные находки, а не первые сессии подряд
            items = random.Random(13).sample(items, min(left, len(items)))
            left -= len(items)
        if not items:
            continue
        print(f"\n== {dataset}: {len(items)} находок")
        rows = run_agent(items, args.workers, explain, FILL / f"{dataset}.jsonl", budget)
        spent = sum((r.get("telemetry") or {}).get("cost", 0) for r in rows)
        if budget:
            budget -= spent
            if budget <= 0:
                print("Потолок расхода исчерпан, остальные наборы не запускаю")
                break
        caps = spent * CAPS_PER_USD
        each = caps / max(len(rows), 1)
        print(f"{dataset}: ответов {len(rows)}, капсов {caps:,.0f}, на находку {each:,.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
