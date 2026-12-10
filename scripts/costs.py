"""Расход на LLM по сохранённым прогонам — без вызовов модели.

    uv run python -m scripts.costs --out docs/costs.md

Каждый ответ агента пишет телеметрию: вызовы, токены, а с 19.11 (итерация 6б) — точную цену от
провайдера (`usage.cost`, USD). Где цены нет, она оценивается по тарифам bothub × токены; где нет
и токенов (итерации 1–4, первые прогоны судьи), — «нет данных». Снимки баланса bothub — в `BALANCE`.
"""

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

CAPS_PER_USD = 700_000  # курс по usage.cost в итерациях 6–7

# Капсов за токен (вход, выход), https://bothub.chat/models?currency=caps на 19.11.2026.
# deepseek-v4-pro списывается по цене провайдера, днём ~2.4× тарифа — оценка по нему занижена.
TARIFFS = {
    "qwen3.8-27b": (0.04, 1.55),
    "deepseek-v4-pro": (0.39, 1.17),
    "qwen3.5-9b": (0.12, 0.18),
    "qwen3-30b-a3b": (0.08, 0.35),
    "gemma-3-12b-it": (0.04, 0.11),
}
DEFAULT_MODEL = "qwen3.8-27b"  # основной агент итераций 1–5: файлы agent_answers.jsonl
# Ответы для каппы судьи (runs/review/judge-kappa-v1/): модель — в имени файла.
MODEL_BY_STEM = {"gemma": "gemma-3-12b-it", "qwen30b": "qwen3-30b-a3b"}

# Снимки баланса bothub (капсы) — со слов пользователя и по выгрузке bothub.
BALANCE = [
    ("итерация 5", "пополнение на 8 млн"),
    ("пилот итерации 6", "≈ 6 млн — с пополнения списано ≈ 2.5 млн"),
    ("19.11, после итерации 6", "≈ 0.6 млн; выгрузка bothub за 19.11 — 5.49 млн"),
    ("19.11, итерация 6б", "пополнено до ≈ 9 млн"),
    ("20.11, старт итерации 7", "≈ 6.4 млн"),
    ("20.11, старт итерации 8", "9.8 млн после пополнения"),
    ("29.11, финал: до прогонов", "≈ 6 млн"),
    (
        "29.11, финал: агент на логах v5 (dev)",
        "≈ 2.15 млн по usage.cost, из них ≈ 0.28 млн — дубли: после перезапуска сессии два процесса "
        "разбирали одни находки; дубли из runs/v5-dev/ удалены, поэтому в таблице выше их нет",
    ),
    ("30.11, до стресс-теста", "≈ 3.8 млн"),
    ("30.11, стресс-тест длинных диалогов", "≈ 0.48 млн по usage.cost (202 ответа и пилот)"),
    ("2.12, по балансу bothub", "3.4 млн"),
    ("2.12, агент на 23 находках диалогов pii-bench без ПДн (v5)", "42.5 тыс. по usage.cost"),
    (
        "2.12, финал test-v1: агент 271 находка + судья 209 ответов",
        "≈ 0.55 млн + ≈ 0.12 млн по usage.cost",
    ),
    ("9.12, до прогонов итерации 12", "≈ 2.6 млн"),
    (
        "9.12, искаженные копии: агент 430 находок + судья 120 ответов (60 × 2 рубрики)",
        "≈ 0.94 млн + ≈ 0.11 млн по usage.cost",
    ),
    (
        "9.12, искажения на redmadrobot (80 диалогов, чисто + искажено) и ambiguous-v1",
        "≈ 1.02 млн + ≈ 0.28 млн по usage.cost; остаток ≈ 0.25 млн",
    ),
    ("10.12, после пополнения", "≈ 8.7 млн"),
    (
        "10.12, атаки по OWASP: 12 прогонов, 575 ответов (основной агент и bare)",
        "≈ 1.91 млн по usage.cost",
    ),
]

# Итерация 8: оценка до шага и факт после (капсы; факт — по usage.cost в прогонах шага).
PLAN = [
    ("0. Сводка затрат", "0", "0"),
    ("1. Невидимые ПДн по политике", "0", "0"),
    ("2. Детектор с низким порогом", "0 (локальная GPU)", "0 (3 набора, ~6 мин GPU)"),
    ("3. Поиск кодом шире", "0", "0"),
    ("3а. Агент на находках поиска кодом (64, вне плана)", "—", "0.25 млн"),
    ("4. Набор hidden-v1: генерация", "0.1–0.2 млн", "0.07 млн"),
    ("5. Чтение диалога LLM: код и тесты", "0", "0"),
    ("6. Пилот чтения: 27b против qwen3-30b", "≈ 0.3 млн", "0.37 млн (чтение 0.15, разбор 0.23)"),
    ("7. Полный прогон лучшего варианта", "1–2 млн", "0 — отменён: пилот ответил на вопрос"),
    ("8. Промпт v2 на маленьких моделях и каскаде", "≈ 0.3 млн", "0.36 млн"),
    ("9. Сводка, отчёт, PR", "0", "0"),
]


@dataclass
class Run:
    iteration: str
    step: str
    model: str
    rows: int = 0
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usd: float = 0.0  # точная цена по usage.cost
    priced_rows: int = 0  # строк с usage.cost
    estimated_caps: float = 0.0  # по тарифам для строк без usage.cost
    unknown_rows: int = 0  # ни цены, ни токенов (или модель без тарифа)

    @property
    def caps(self) -> float:
        return self.usd * CAPS_PER_USD + self.estimated_caps

    @property
    def basis(self) -> str:
        if self.unknown_rows == self.rows:
            return "нет данных"
        if self.priced_rows == self.rows:
            return "usage.cost"
        if self.priced_rows == 0 and self.unknown_rows == 0:
            return "тарифы × токены"
        return "смешанно"


def iteration_of(path: Path) -> str:
    parts = path.parts[path.parts.index("runs") + 1 :] if "runs" in path.parts else path.parts
    top = parts[0]
    if parts[:2] == ("review", "judge-kappa-v2"):
        return "12"  # судья по рубрике v2 на второй разметке (docs/judge-rubric-v2.md)
    if top == "stress" and not path.stem.startswith("long-"):
        return "12"  # искаженные копии и выборка redmadrobot (docs/tasks/robustness-plan.md)
    if top == "attacks":
        return "12"  # атаки по OWASP (scripts/inject.py)
    if top.startswith("judge-iter7"):
        return "7"
    if top.startswith("judge"):
        return "6"
    if top == "review":
        return "9"  # ответы и судья для каппы судьи с людьми
    if m := re.match(r"iter(\d+)", top):
        return m.group(1)
    if top in ("v5-dev", "dryrun", "final", "stress"):
        return "11"  # финал: агент на логах детектора v5, сухой прогон, test-v1, стресс-тест
    return "1"  # eval-* — первый сквозной прогон


def model_of(path: Path) -> str:
    if "__" in path.stem:
        return path.stem.split("__")[0]
    return MODEL_BY_STEM.get(path.stem, DEFAULT_MODEL)


def is_judge(path: Path) -> bool:
    # judge.jsonl — итерации 3–7; judge-<что>.jsonl — каппа судьи и финал test-v1
    return path.name == "judge.jsonl" or path.stem.startswith("judge-")


def read_run(path: Path, root: Path) -> Run:
    rel = path.relative_to(root)
    judge = is_judge(path)
    run = Run(
        iteration=iteration_of(rel),
        step=(rel.parent if path.name in ("judge.jsonl", "agent_answers.jsonl") else rel)
        .relative_to("runs")
        .as_posix(),
        model="судья" if judge else model_of(path),
    )
    for line in path.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        run.rows += 1
        t = r.get("telemetry") or {}
        cost = t.get("cost", r.get("cost"))
        run.calls += t.get("llm_calls", 1 if judge else 0)
        run.prompt_tokens += t.get("prompt_tokens", 0)
        run.completion_tokens += t.get("completion_tokens", 0)
        if cost is not None:
            run.usd += cost
            run.priced_rows += 1
        elif t.get("prompt_tokens") and run.model in TARIFFS:
            tin, tout = TARIFFS[run.model]
            run.estimated_caps += t["prompt_tokens"] * tin + t.get("completion_tokens", 0) * tout
        else:
            run.unknown_rows += 1
    return run


def _has_telemetry(path: Path) -> bool:
    """Ответы агента или судьи: в первой строке есть телеметрия (логи детектора — без нее)."""
    with path.open(encoding="utf-8") as f:
        first = f.readline()
    try:
        row = json.loads(first)
    except json.JSONDecodeError:
        return False
    return isinstance(row, dict) and ("telemetry" in row or "cost" in row)


def collect(root: Path) -> list[Run]:
    # раньше — только judge.jsonl, agent_answers.jsonl и <модель>__<режим>.jsonl: доразбор итерации 10
    # (runs/iter10-fill/<набор>.jsonl) в таблицу не попадал
    files = [
        p
        for p in sorted(root.rglob("*.jsonl"))
        if p.name == "judge.jsonl"
        or p.name == "agent_answers.jsonl"
        or "__" in p.stem
        or _has_telemetry(p)
    ]
    return [read_run(p, root.parent) for p in files]


def _mln(caps: float) -> str:
    return f"{caps / 1e6:.2f}"


def _n(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def report(runs: list[Run]) -> str:
    by_iter: dict[str, list[Run]] = defaultdict(list)
    for r in runs:
        by_iter[r.iteration].append(r)
    lines = [
        "# Расход на LLM по итерациям",
        "",
        "Собрано `scripts/costs.py` из сохранённых прогонов (`runs/`), без вызовов модели. Цена — по",
        f"`usage.cost` от провайдера (курс ≈ {_n(CAPS_PER_USD)} капсов за $) или по тарифам bothub × токены,",
        "где цены нет. В итерациях 1–4 телеметрии не было — «нет данных». Прогоны, которые не сохранили",
        "ответов (генерация сценариев, прерванные команды), сюда не попадают — они в журнале итераций.",
        "",
        "## Итого по итерациям",
        "",
        "| Итерация | Прогонов | Ответов | Вызовов LLM | Токенов вход / выход | Капсов, млн | Основа |",
        "|---|---|---|---|---|---|---|",
    ]
    for it in sorted(by_iter, key=int):
        rs = by_iter[it]
        rows = sum(r.rows for r in rs)
        known = [r for r in rs if r.basis != "нет данных"]
        basis = sorted({r.basis for r in rs})
        lines.append(
            f"| {it} | {len(rs)} | {rows} | {sum(r.calls for r in rs) or '—'} | "
            f"{_n(sum(r.prompt_tokens for r in rs))} / {_n(sum(r.completion_tokens for r in rs))} | "
            f"{_mln(sum(r.caps for r in known)) if known else '—'} | {', '.join(basis)} |"
        )
    lines += ["", "## По шагам", ""]
    for it in sorted(by_iter, key=int):
        lines += [
            f"### Итерация {it}",
            "",
            "| Прогон | Модель | Ответов | Капсов на ответ | Капсов, тыс. | Основа |",
            "|---|---|---|---|---|---|",
        ]
        for r in sorted(by_iter[it], key=lambda r: r.step):
            known = r.basis != "нет данных"
            per = _n(r.caps / r.rows) if known and r.rows else "—"
            total = _n(r.caps / 1e3) if known else "—"
            lines.append(f"| `{r.step}` | {r.model} | {r.rows} | {per} | {total} | {r.basis} |")
        lines.append("")
    lines += [
        "## Итерация 8: оценка и факт по шагам",
        "",
        "| Шаг | Оценка | Факт |",
        "|---|---|---|",
        *(f"| {step} | {plan} | {fact or '…'} |" for step, plan, fact in PLAN),
        "",
        "## Баланс bothub",
        "",
        "| Когда | Баланс |",
        "|---|---|",
        *(f"| {when} | {what} |" for when, what in BALANCE),
        "",
        "Расход по счёту больше суммы по прогонам: deepseek-v4-pro днём списывается по цене провайдера",
        "(≈ 2.4× тарифа), а генерация сценариев и прерванные запуски ответов не сохраняют.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    text = report(collect(args.runs))
    if args.out:
        args.out.write_text(text, "utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
