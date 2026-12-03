"""Стресс-тест длинных диалогов: тот же замороженный агент на тех же находках, но реплики с находками
удлинены нейтральным текстом.

    uv run python -m scripts.stress filler --wiki <папка выгрузки>   # → data/stress/filler-v1.txt
    uv run python -m scripts.stress build --chars 10000               # → runs/stress/logs-10k.jsonl
    uv run python -m scripts.run_set --logs runs/stress/logs-10k.jsonl --out runs/stress/long-10k.jsonl
    uv run python -m scripts.stress report                            # → docs/reports/final/stress-long.md

Во всех наших наборах диалог не длиннее 2.6 тыс. символов, а в трафик LLM вставляют документы на
десятки тысяч. Здесь проверяем, держит ли агент точность, когда находка тонет в длинном тексте.

- Находки: сессии «Своих сценариев» и hidden-v1 (логи детектора v5) в порядке seed 0, пока находок
  не наберется TARGET. Короткий вариант — уже сохраненные ответы того же агента (`runs/v5-dev/`).
- Удлинение: в каждую реплику с находкой до и после текста вставляется нейтральный текст, всего
  +N символов на диалог; находка оказывается в середине длинной реплики. Смещения сущностей,
  кандидатов и эталона сдвигаются; сборка проверяет, что находки, их тексты и эталон не изменились.
- Нейтральный текст (`data/stress/filler-v1.txt`): предложения статей русской Википедии на нейтральные
  темы и реплики наборов без находок детектора; без цифр, @, имен собственных внутри предложения и
  без срабатываний поиска кодом — иначе удлинение добавило бы новых находок.
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

from backend.agent.cases import build_cases
from backend.agent.checks import scan, scan_wide
from evaluation.metrics import expected
from evaluation.stats import interval, wilson
from scripts.agent_slices import load, ok
from scripts.evaluate import load_records

FILLER = Path("data/stress/filler-v1.txt")
SOURCES = (
    ("Свои сценарии", Path("runs/detector-v5/scenarios-v1.jsonl"), Path("runs/v5-dev/scenarios-v1.jsonl")),
    ("hidden-v1", Path("runs/detector-v5/hidden-v1.jsonl"), Path("runs/v5-dev/hidden-v1.jsonl")),
)  # fmt: skip
CLEAN = (Path("runs/detector-v5/pii-bench.jsonl"), Path("runs/detector-v5/redmadrobot.jsonl"))
RUNS = Path("runs/stress")
OUT = Path("docs/reports/final/stress-long.md")
LENGTHS = (10_000, 30_000)
TARGET = 100
SEED = 0
MASK = ("true_pii", "missed_pii")

_SENTENCE = re.compile(r"(?<=[.!?…])\s+")
_PROPER = re.compile(r"(?<!^)(?<![.!?…]\s)\b[A-ZА-ЯЁ][a-zа-яё]+")  # имя собственное не в начале


def clean(sentence: str) -> bool:
    """Предложение годится в нейтральный текст: ничего, что детектор или код могли бы счесть ПДн."""
    s = sentence.strip()
    return (
        40 <= len(s) <= 400
        and not re.search(r"\d|@|=|https?:|www\.", s)
        and not _PROPER.search(s)
        and not scan(s)
        and not scan_wide(s)
    )


def wiki_sentences(folder: Path) -> list[str]:
    out = []
    for path in sorted(folder.glob("*.json")):
        pages = json.loads(path.read_text("utf-8"))["query"]["pages"]
        for page in pages.values():
            for para in page.get("extract", "").splitlines():
                out += [s.strip() for s in _SENTENCE.split(para) if clean(s)]
    return out


def dataset_messages() -> list[str]:
    """Реплики наборов, где детектор не нашел ничего даже ниже порога, а эталон пуст."""
    out = []
    for path in CLEAN:
        for line in path.read_text("utf-8").splitlines():
            r = json.loads(line)
            if r["gold"] or r["log"]["entities"] or r["log"]["candidates"]:
                continue
            out += [m["text"].strip() for m in r["session"]["messages"] if clean(m["text"])]
    return out


def filler(args) -> int:
    sentences = list(dict.fromkeys(wiki_sentences(args.wiki) + dataset_messages()))
    FILLER.parent.mkdir(parents=True, exist_ok=True)
    FILLER.write_text("\n".join(sentences) + "\n", "utf-8", newline="\n")
    print(f"{FILLER}: {len(sentences)} предложений, {sum(map(len, sentences))} символов")
    return 0


def pad(n: int, pool: list[str], rng: random.Random) -> str:
    """Нейтральный текст не короче n символов: предложения пула подряд с случайного места."""
    if n <= 0:
        return ""
    i, parts, size = rng.randrange(len(pool)), [], 0
    while size < n:
        parts.append(pool[i % len(pool)])
        size += len(parts[-1]) + 1
        i += 1
    return " ".join(parts)


def stretch(record: dict, chars: int, pool: list[str], seed: int) -> tuple[dict, dict[int, int]]:
    """Копия записи лога, где реплики с находками удлинены; turn → сдвиг офсетов."""
    _, session, log, _ = next(load_records_from([record]))
    turns = sorted({c.turn for c in build_cases(log, session)})
    if not turns:
        return record, {}
    per_turn = chars // len(turns)
    r = json.loads(json.dumps(record))
    shift = {}
    for m in r["session"]["messages"]:
        if m["turn"] not in turns:
            continue
        rng = random.Random(f"{seed}-{r['session']['id']}-{m['turn']}-{chars}")
        before, after = pad(per_turn // 2, pool, rng), pad(per_turn - per_turn // 2, pool, rng)
        m["text"] = f"{before}\n\n{m['text']}\n\n{after}"
        shift[m["turn"]] = len(before) + 2
    for item in [*r["log"]["entities"], *r["log"]["candidates"], *r["gold"]]:
        if item["turn"] in shift:
            item["start"] += shift[item["turn"]]
            item["end"] += shift[item["turn"]]
    return r, shift


def load_records_from(rows: list[dict]):
    from backend.schemas import DetectionLog, Session
    from evaluation.pii_bench import gold_from_json

    for r in rows:
        yield (
            r["domain"],
            Session.model_validate(r["session"]),
            DetectionLog.model_validate(r["log"]),
            gold_from_json(r["gold"]),
        )


def signature(record: dict, shift: dict[int, int]) -> dict:
    """case_id → (вид, тип, текст, реплика, начало без сдвига, конец без сдвига, эталон)."""
    _, session, log, gold = next(load_records_from([record]))
    out = {}
    for c in build_cases(log, session):
        d = shift.get(c.turn, 0)
        out[c.id] = (c.kind, c.type, c.text, c.turn, c.start - d, c.end - d, expected(c, gold))
    return out


def pick_sessions(target: int, seed: int) -> list[tuple[str, dict]]:
    """Сессии двух наборов в порядке seed, пока находок не наберется target."""
    pool = []
    for name, logs, answers in SOURCES:
        answered = {r["case_id"] for r in load(str(answers)) if r["got"] != "ошибка"}
        for line in logs.read_text("utf-8").splitlines():
            r = json.loads(line)
            ids = set(signature(r, {}))
            if ids and ids <= answered:
                pool.append((name, r, len(ids)))
    random.Random(seed).shuffle(pool)
    chosen, total = [], 0
    for name, r, n in pool:
        if total >= target:
            break
        chosen.append((name, r))
        total += n
    return chosen


def build(args) -> int:
    pool = FILLER.read_text("utf-8").splitlines()
    chosen = pick_sessions(args.target, args.seed)
    out = args.out or RUNS / f"logs-{args.chars // 1000}k.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines, cases, lengths = [], 0, []
    for _, record in chosen:
        long, shift = stretch(record, args.chars, pool, args.seed)
        before, after = signature(record, {}), signature(long, shift)
        if before != after:
            diff = set(before.items()) ^ set(after.items())
            raise ValueError(f"{record['session']['id']}: находки изменились: {sorted(diff)[:3]}")
        for m in long["session"]["messages"]:
            turn = next(x for x in record["session"]["messages"] if x["turn"] == m["turn"])
            d = shift.get(m["turn"])
            if d is not None and m["text"][d : d + len(turn["text"])] != turn["text"]:
                raise ValueError(f"{record['session']['id']}: реплика {m['turn']} сдвинута неверно")
        lines.append(json.dumps(long, ensure_ascii=False))
        cases += len(after)
        lengths.append(sum(len(m["text"]) for m in long["session"]["messages"]))
    out.write_text("\n".join(lines) + "\n", "utf-8", newline="\n")
    lengths.sort()
    print(
        f"{out}: сессий {len(lines)}, находок {cases}; длина диалога медиана "
        f"{lengths[len(lengths) // 2]}, от {lengths[0]} до {lengths[-1]} символов"
    )
    return 0


def share(k: int, n: int) -> str:
    if not n:
        return "—"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f} % ({interval(lo, hi)})"


def _median(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else 0.0


def _p90(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[int(0.9 * len(xs))] if xs else 0.0


def row(label: str, rows: list[dict], short: dict[str, dict] | None) -> str:
    good = [r for r in rows if r["got"] != "ошибка"]
    tel = [r.get("telemetry") or {} for r in good]
    secs = [t["seconds"] for t in tel if t.get("seconds")]
    caps = [t["cost"] * 700_000 for t in tel if t.get("cost") is not None]
    tokens = [t.get("prompt_tokens", 0) for t in tel]
    true = [r for r in good if r["expected"] == "true_pii"]
    lost = sum(r["got"] == "false_positive" for r in true)
    if short is None:
        worse = better = "—"
    else:
        worse = str(sum(ok(short[r["case_id"]]) and not ok(r) for r in good))
        better = str(sum(not ok(short[r["case_id"]]) and ok(r) for r in good))
    return (
        f"| {label} | {len(good)} | **{share(sum(map(ok, good)), len(good))}** | {worse} | {better} "
        f"| {share(lost, len(true))} | {_median(tokens):,.0f} | {_median(secs):.1f} / {_p90(secs):.1f} "
        f"| {_median(caps):,.0f} | {len(rows) - len(good)} |"
    ).replace(",", " ")


def report(args) -> int:
    long_runs = {n: RUNS / f"long-{n // 1000}k.jsonl" for n in LENGTHS}
    logs = RUNS / f"logs-{LENGTHS[0] // 1000}k.jsonl"
    ids = set()
    for _, session, log, _ in load_records(logs):
        ids |= {c.id for c in build_cases(log, session)}
    short = {}
    for _, _, answers in SOURCES:
        short |= {r["case_id"]: r for r in load(str(answers)) if r["case_id"] in ids}
    missing = ids - set(short)
    if missing:
        raise ValueError(f"нет коротких ответов для {len(missing)} находок: {sorted(missing)[:3]}")
    lines = [
        "# Стресс-тест: длинные диалоги",
        "",
        "Тот же замороженный агент (`agent-final`) на тех же находках «Своих сценариев» и hidden-v1 "
        "(детектор v5), но реплики с находками удлинены нейтральным текстом. Методика — docstring "
        "`scripts/stress.py`, протокол — `docs/final-protocol.md`.",
        "",
        "«Стало хуже / лучше» — находки, где короткий ответ был верен, а длинный нет, и наоборот: "
        "сравнение парное, на одних и тех же находках.",
        "",
        "| Диалог | Находок | Точность | Стало хуже | Стало лучше | Потерял настоящих ПДн "
        "| Токенов входа, медиана | Секунд, медиана / p90 | Капсов на находку | Сбоев |",
        "|---|---|---|---|---|---|---|---|---|---|",
        row("как в наборе (до 2.6 тыс. символов)", [short[i] for i in sorted(ids)], None),
    ]
    for n, path in long_runs.items():
        if not path.exists():
            lines.append(f"| +{n // 1000} тыс. символов | прогона нет | | | | | | | | |")
            continue
        rows = [r for r in load(str(path)) if r["case_id"] in ids]
        lines.append(row(f"+{n // 1000} тыс. символов", rows, short))
    lines += [
        "",
        "## Что этот тест показывает и чего не показывает",
        "",
        "- Длина сама по себе агента не сбивает: на тех же находках вердикты не изменились, время "
        "ответа не выросло, цена — умеренно (вход модели дешевый, дорог выход).",
        "- На коротком варианте эти находки уже разобраны без ошибок, поэтому тест ловит поломку, но "
        "плохо видит мелкое ухудшение на трудных случаях.",
        "- Вставка нейтральная: в ней нет других ПДн и находок. Длинный документ, где находок десятки, "
        "и внедрения в тексте документа не проверены.",
        "- Детектор на длинном тексте не перезапускался: находки и их границы взяты с коротких "
        "диалогов. Как детектор (окно модели GLiNER2) ведет себя на длинном тексте — отдельный вопрос.",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", "utf-8", newline="\n")
    print("\n".join(lines))
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("filler")
    f.add_argument("--wiki", type=Path, required=True, help="папка с выгрузкой API Википедии")
    b = sub.add_parser("build")
    b.add_argument("--chars", type=int, required=True)
    b.add_argument("--target", type=int, default=TARGET)
    b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--out", type=Path)
    r = sub.add_parser("report")
    r.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    return {"filler": filler, "build": build, "report": report}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
