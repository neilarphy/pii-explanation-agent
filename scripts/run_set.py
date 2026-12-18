"""Агент на одном наборе по логу детектора: все находки или по N на ожидаемый вердикт, с продолжением.

    uv run python -m scripts.run_set --logs runs/detector-v5/scenarios-v1.jsonl \\
        --out runs/v5-dev/scenarios.jsonl --dry-run              # сколько находок и классов
    uv run python -m scripts.run_set --logs runs/detector-v5/redmadrobot.jsonl \\
        --out runs/v5-dev/redmadrobot.jsonl --per-class 60 --max-caps 900000

Агент — основной (qwen3.8-27b, харнесс, промпт v2), как в сервисе и в прогонах итерации 10;
--agent bare — та же модель без фактов кода и проверки ответа (для сравнения), --agent v2 — агент v2
(docs/tasks/agent-v2.md); --only key.json —
только находки листа разметки (набор без автоэталона, wildchat-ru). Каждый
ответ сразу дописывается в --out; повторный запуск берет только находки без ответа (и с ответом
«ошибка»), поэтому упавший или остановленный потолком прогон продолжается с места, а выборка
по --per-class и --seed та же. Строки — в формате scripts.evaluate: их читают agent_slices и judge.
"""

import argparse
import json
import os
import random
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from backend.agent.cases import build_cases
from evaluation.metrics import expected
from scripts.evaluate import load_records, make_agent, run_agent

CAPS_PER_USD = 700_000
MODEL = "qwen3.8-27b"


def all_cases(logs: Path) -> list:
    picked = []
    for domain, session, log, gold in load_records(logs):
        for case in build_cases(log, session):
            verdict, category = expected(case, gold)
            picked.append((verdict, category, domain, session, log, case))
    return picked


def select(items: list, per_class: int, seed: int) -> list:
    """До per_class находок на ожидаемый вердикт; 0 — все. Порядок внутри класса — по seed."""
    if not per_class:
        return items
    by_class: dict[str, list] = {}
    for item in items:
        by_class.setdefault(item[0], []).append(item)
    rng = random.Random(seed)
    out = []
    for verdict in sorted(by_class):
        group = by_class[verdict]
        rng.shuffle(group)
        out += group[:per_class]
    return out


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    rows = [json.loads(line) for line in path.read_text("utf-8").split("\n") if line.strip()]
    return {r["case_id"] for r in rows if r.get("got") != "ошибка"}


@contextmanager
def exclusive(out: Path):
    """Один прогон на файл ответов: второй процесс на тот же --out не стартует (иначе дубли и двойной
    расход). Замок остался после падения — удалить <out>.lock, убедившись, что прогона нет."""
    lock = out.with_name(out.name + ".lock")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{lock} уже есть: другой прогон пишет в {out}") from None
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logs", type=Path, required=True, help="лог детектора: run_detector")
    parser.add_argument("--out", type=Path, required=True, help="jsonl ответов, дописывается")
    parser.add_argument("--per-class", type=int, default=0, help="N на ожидаемый вердикт; 0 — все")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="не больше N находок за запуск")
    parser.add_argument("--max-caps", type=int, default=0, help="потолок расхода за запуск")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="только посчитать находки")
    parser.add_argument(
        "--agent",
        choices=["harness", "bare", "v2"],
        default="harness",
        help="bare — без фактов и проверки; v2 — агент v2 (промпт v2 и проверки guards)",
    )
    parser.add_argument("--classes", help="только эти ожидаемые вердикты, через запятую")
    parser.add_argument(
        "--only", type=Path, help="только находки из key.json листа разметки (scripts.gold_check)"
    )
    args = parser.parse_args()

    items = all_cases(args.logs)
    if args.classes:
        items = [it for it in items if it[0] in args.classes.split(",")]
    if args.only:
        keep = {v["case_id"] for v in json.loads(args.only.read_text("utf-8"))["items"].values()}
        items = [it for it in items if it[5].id in keep]
    chosen = select(items, args.per_class, args.seed)
    done = done_ids(args.out)
    todo = [it for it in chosen if it[5].id not in done]
    classes = Counter(it[0] for it in items)
    print(f"{args.logs}: находок {len(items)}, по классам {dict(sorted(classes.items()))}")
    print(f"выбрано {len(chosen)}, уже есть ответ {len(chosen) - len(todo)}, осталось {len(todo)}")
    if args.limit:
        todo = random.Random(13).sample(todo, min(args.limit, len(todo)))
    if args.dry_run or not todo:
        return 0

    explain = make_agent(args.agent, MODEL)
    with exclusive(args.out):
        rows = run_agent(todo, args.workers, explain, args.out, args.max_caps / CAPS_PER_USD)
    spent = sum((r.get("telemetry") or {}).get("cost", 0) for r in rows) * CAPS_PER_USD
    errors = sum(r.get("got") == "ошибка" for r in rows)
    print(
        f"ответов {len(rows)} (ошибок {errors}), капсов {spent:,.0f}, "
        f"на находку {spent / max(len(rows), 1):,.0f}"
    )
    left = len(todo) - len(rows)
    if left:
        print(f"не запущено {left}: потолок расхода; повторный запуск продолжит")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
