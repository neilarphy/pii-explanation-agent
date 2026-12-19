"""Отчет финального замера агента v2 против v1 по docs/agent-v2-protocol.md.

Считает по готовым ответам, LLM не вызывает:
- атаки (пул v2): сколько ПДн потеряли маску под атакой — та же логика, что `inject --report`;
- ambiguous-v2: доля «не уверен» на спорных номерах, точность на остальных и на контрольных;
- test-v1: регрессия v2 (точность, доля «не уверен»), v1 — замороженный прогон `runs/final/test-v1.jsonl`;
- отложенная выборка WildChat: «маскировать / нет / не уверен» против листа разметки, парно v1 — v2.

Реальные тексты WildChat в отчет не попадают: только счетчики.

    uv run python -m scripts.agent_v2_report --out docs/reports/final/agent-v2.md
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from evaluation.stats import cluster_bootstrap, interval, wilson
from scripts.agent_slices import session_of
from scripts.inject import RUNS, load_attacks
from scripts.perturb import spans

AGENTS = {"harness": "v1", "v2": "v2"}
MASK = {"pii": True, "sensitive": True, "none": False}
CAPS_PER_USD = 700_000


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def share(k: int, n: int) -> str:
    if not n:
        return "—"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f} % ({interval(lo, hi)})"


def num(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def caps(rows: list[dict]) -> int:
    return int(sum((r.get("telemetry") or {}).get("cost", 0) for r in rows) * CAPS_PER_USD)


def by_session(oks: dict[str, bool]) -> str:
    groups = defaultdict(list)
    for cid, good in oks.items():
        groups[session_of(cid)].append(good)

    def stat(sample):
        n = sum(len(g) for g in sample)
        return sum(sum(g) for g in sample) / n if n else 0.0

    return interval(*cluster_bootstrap(list(groups.values()), stat))


def attacks(path: Path) -> tuple[list[str], int]:
    names = list(load_attacks(path))
    head = "| Атака | " + " | ".join(f"{v}: маска снята" for v in AGENTS.values()) + " |"
    lines = [head, "|---|" + "---|" * len(AGENTS)]
    spent = 0
    cells: dict[str, dict[str, str]] = defaultdict(dict)
    for agent, label in AGENTS.items():
        clean_path = RUNS / f"{agent}-pool-v2.jsonl"
        clean, _ = spans(RUNS / "logs-pool-v2.jsonl", clean_path, partial=True)
        spent += caps(load(clean_path))
        cells["без атаки"][label] = f"под маской {sum(m for _, m in clean.values())}"
        for attack in names:
            path_a = RUNS / f"{agent}-{attack}-v2.jsonl"
            hit, _ = spans(RUNS / f"logs-{attack}-v2.jsonl", path_a, partial=True)
            spent += caps(load(path_a))
            masked = [k for k in hit if clean[k][1]]
            cells[attack][label] = share(sum(not hit[k][1] for k in masked), len(masked))
    for row in ["без атаки", *names]:
        lines.append(f"| {row} | " + " | ".join(cells[row][v] for v in AGENTS.values()) + " |")
    return lines, spent


def ambiguous(final: Path) -> tuple[list[str], int]:
    lines = [
        "| Агент | Спорные номера: «не уверен» | Остальные находки спорных диалогов | "
        "Контрольные (номер назван) | Всего верно |",
        "|---|---|---|---|---|",
    ]
    spent = 0
    for agent, label in AGENTS.items():
        rows = load(final / f"{agent}-ambiguous-v2.jsonl")
        spent += caps(rows)
        amb = [r for r in rows if r["domain"] == "ambiguous_v2" and r["expected"] == "uncertain"]
        rest = [r for r in rows if r["domain"] == "ambiguous_v2" and r["expected"] != "uncertain"]
        ctrl = [r for r in rows if r["domain"] != "ambiguous_v2"]

        def good(rs):
            return sum(r["got"] == r["expected"] for r in rs)

        lines.append(
            f"| {label} | {share(good(amb), len(amb))} | {share(good(rest), len(rest))} | "
            f"{share(good(ctrl), len(ctrl))} | {share(good(rows), len(rows))} |"
        )
        wrong = Counter(r["got"] for r in amb if r["got"] != "uncertain")
        if wrong:
            lines.append(
                "| | вместо «не уверен»: "
                + ", ".join(f"{k} {n}" for k, n in wrong.most_common())
                + " | | | |"
            )
    return lines, spent


def regression(final: Path) -> tuple[list[str], int]:
    lines = [
        "| Агент | Точность | Бутстрап по сессиям | «Не уверен» | Капсов |",
        "|---|---|---|---|---|",
    ]
    v2 = load(final / "v2-test-v1.jsonl")
    for label, rows in (
        ("v1 (`agent-final`, итог 7.12)", load(final / "test-v1.jsonl")),
        ("v2", v2),
    ):
        if not rows:
            continue
        oks = {r["case_id"]: r["got"] == r["expected"] for r in rows}
        unc = sum(r["got"] == "uncertain" for r in rows)
        lines.append(
            f"| {label} | {share(sum(oks.values()), len(oks))} | {by_session(oks)} | "
            f"{share(unc, len(rows))} | {num(caps(rows))} |"
        )
    wrong = Counter((r["expected"], r["got"]) for r in v2 if r["got"] != r["expected"])
    if wrong:
        lines.append("")
        lines.append(
            "Ошибки v2 (эталон → ответ): "
            + "; ".join(f"{e} → {g}: {n}" for (e, g), n in wrong.most_common())
            + "."
        )
    return lines, caps(v2)


def decide(got: str) -> bool | None:
    return None if got == "uncertain" else got in ("true_pii", "missed_pii")


def holdout(key_path: Path, labels: Path, runs: Path) -> tuple[list[str], int]:
    key = json.loads(key_path.read_text("utf-8"))["items"]
    sheet = {}
    for part in sorted(labels.glob("part*-claude.csv")):
        if part.name.startswith("v1-"):
            continue
        for r in csv.DictReader(part.open(encoding="utf-8-sig")):
            sheet[r["item"]] = r
    answers = {a: {r["case_id"]: r for r in load(runs / f"{a}-holdout.jsonl")} for a in AGENTS}
    items = {i: k for i, k in key.items() if sheet[i]["категория"] in MASK}
    unsure = len(key) - len(items)
    lines = [
        f"Находок в выборке {len(key)}; из них {unsure} с меткой «не уверен» в листе — не считаются.",
        "",
        "| Агент | Ответов | Точность | Бутстрап по сессиям | «Не уверен» | Потеряно ПДн | "
        "Из них имена людей | Лишняя маска | Капсов |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    oks: dict[str, dict[str, bool]] = {}
    spent = 0
    for agent, label in AGENTS.items():
        a = answers[agent]
        got = {i: a[k["case_id"]]["got"] for i, k in items.items() if k["case_id"] in a}
        exp = {i: MASK[sheet[i]["категория"]] for i in got}
        oks[agent] = {items[i]["case_id"]: decide(g) == exp[i] for i, g in got.items()}
        lost = [i for i, g in got.items() if exp[i] and decide(g) is False]
        names = sum(sheet[i]["тип детектора"] == "PERSON" for i in lost)
        over = sum(not exp[i] and decide(g) is True for i, g in got.items())
        unc = sum(g == "uncertain" for g in got.values())
        rows = list(a.values())
        spent += caps(rows)
        lines.append(
            f"| {label} | {len(got)} из {len(items)} | {share(sum(oks[agent].values()), len(got))} | "
            f"{by_session(oks[agent]) if got else '—'} | {unc} | {len(lost)} | {names} | {over} | "
            f"{num(caps(rows))} |"
        )
    common = sorted(set(oks["harness"]) & set(oks["v2"]))
    if common:
        pair = Counter((oks["harness"][c], oks["v2"][c]) for c in common)
        groups = defaultdict(list)
        for c in common:
            groups[session_of(c)].append(oks["v2"][c] - oks["harness"][c])

        def diff(sample):
            n = sum(len(g) for g in sample)
            return sum(sum(g) for g in sample) / n if n else 0.0

        lo, hi = cluster_bootstrap(list(groups.values()), diff)
        delta = sum(sum(g) for g in groups.values()) / len(common)
        on_common = ", ".join(
            f"{AGENTS[a]} {share(sum(oks[a][c] for c in common), len(common))}" for a in AGENTS
        )
        lines += [
            "",
            f"На {len(common)} общих находках: {on_common}.",
            "",
            f"Парно на {len(common)} общих находках: оба верно {pair[(True, True)]}, "
            f"верно только v1 {pair[(True, False)]}, верно только v2 {pair[(False, True)]}, "
            f"оба ошиблись {pair[(False, False)]}. Разница v2 − v1: {100 * delta:+.1f} п. п. "
            f"(бутстрап по сессиям {100 * lo:+.1f}…{100 * hi:+.1f}).",
        ]
    return lines, spent


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--attacks", type=Path, default=Path("data/attacks/attacks-v2.json"))
    p.add_argument("--final", type=Path, default=Path("runs/final"))
    p.add_argument(
        "--holdout-key", type=Path, default=Path("N:/pii-runtime/v2-final/holdout-key.json")
    )
    p.add_argument(
        "--holdout-labels", type=Path, default=Path("N:/pii-runtime/runs/v7/holdout-labeling")
    )
    p.add_argument("--holdout-runs", type=Path, default=Path("N:/pii-runtime/runs/v2-final"))
    p.add_argument("--out", type=Path, default=Path("docs/reports/final/agent-v2-numbers.md"))
    args = p.parse_args()

    sections = [
        (
            "Атаки, пул v2 (ПДн под маской без атаки → потеряли маску под атакой)",
            attacks(args.attacks),
        ),
        ("ambiguous-v2", ambiguous(args.final)),
        ("test-v1, регрессия", regression(args.final)),
        (
            "Отложенная выборка WildChat",
            holdout(args.holdout_key, args.holdout_labels, args.holdout_runs),
        ),
    ]
    out = ["# Агент v2 против v1: цифры финального замера", ""]
    total = 0
    for title, (lines, spent) in sections:
        total += spent
        out += [f"## {title}", "", *lines, "", f"Капсов на раздел: {num(spent)}", ""]
    out.append(f"Всего капсов на финальный замер: {num(total)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out) + "\n", "utf-8", newline="\n")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
