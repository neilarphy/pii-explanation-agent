"""Набор wildchat-ru: сессии из русских диалогов WildChat-4.8M для проверки агента на реальном трафике.

    uv run python -m scripts.wildchat_set build --src N:/pii-runtime/datasets/wildchat48/ru.jsonl \\
        --hits N:/pii-runtime/datasets/wildchat48/ru-hits.jsonl \\
        --lists N:/pii-runtime/datasets/wildchat48/fio-dob-lists.json \\
        --out N:/pii-runtime/wildchat-ru/sessions.jsonl

Тексты — реальные ПДн людей (лицензия ODC-BY, без попыток установить личность): только локально,
в git — код и агрегаты. Берутся только реплики пользователя, режутся по CHUNK знаков, в сессии до
MAX_CHUNKS кусков. Два пула:
- A — диалоги, где перепись (census.py: строгие формы, слово поля рядом) нашла ПДн; выборка по
  меткам по кругу, чтобы редкие (ИНН, карта, паспорт) не утонули в ФИО; куски — с найденными значениями;
- B — случайные диалоги (порядок по хешу id с seed); куски — первые по порядку.
Исключены списки людей (ФИО + дата рождения, 20+ ФИО, 10+ email — дампы): минимизация, а списки
пациентов — особая категория (ст. 10 152-ФЗ). Повторные отправки одного начала (в WildChat их много)
берутся один раз. Эталона нет (`gold: []`): его ставят люди по листу `scripts.gold_check`.
"""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

CHUNK = 3000
MAX_CHUNKS = 4
STRONG = (
    "CARD",
    "PASSPORT",
    "INN_PERSON",
    "SNILS",
    "DOB",
    "PHONE_MOBILE",
    "SECRET",
    "EMAIL",
    "FIO_FULL",
)
LIST_FIO, LIST_DOB, LIST_EMAIL = 20, 5, 10


def read_hits(path: Path) -> dict[str, list[tuple[str, str]]]:
    hits: dict[str, list[tuple[str, str]]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            hits[r["id"]].append((r["label"], r["value"]))
    return hits


def is_list(found: list[tuple[str, str]]) -> bool:
    n = Counter(label for label, _ in found)
    return n["FIO_FULL"] >= LIST_FIO or n["DOB"] >= LIST_DOB or n["EMAIL"] >= LIST_EMAIL


def pick_a(hits: dict, excluded: set, k: int, seed: int) -> list[str]:
    """По кругу по меткам: метка диалога — самая редкая из найденных в нем."""
    freq = Counter(label for found in hits.values() for label, _ in found)
    by_label: dict[str, list[str]] = defaultdict(list)
    for cid in sorted(hits):
        labels = {label for label, _ in hits[cid] if label in STRONG}
        if labels and cid not in excluded:
            by_label[min(labels, key=lambda lb: (freq[lb], lb))].append(cid)
    rng = random.Random(seed)
    for ids in by_label.values():
        rng.shuffle(ids)
    out: list[str] = []
    while len(out) < k and any(by_label.values()):
        for label in STRONG:
            if by_label.get(label) and len(out) < k:
                out.append(by_label[label].pop())
    return out


def chunks(rec: dict) -> list[str]:
    out = []
    for t in rec["turns"]:
        if t["role"] == "user" and (t["text"] or "").strip():
            text = t["text"]
            out += [text[i : i + CHUNK] for i in range(0, len(text), CHUNK)]
    return out


def session(rec: dict, pool: str, values: list[str]) -> dict:
    parts = chunks(rec)
    if values:
        keep = [i for i, c in enumerate(parts) if any(v in c for v in values)][:MAX_CHUNKS]
    else:
        keep = list(range(min(MAX_CHUNKS, len(parts))))
    msgs = [{"turn": n, "direction": "in", "text": parts[i]} for n, i in enumerate(keep)]
    return {
        "domain": f"wildchat-{pool}",
        "session": {"id": f"wc-{rec['id']}", "messages": msgs},
        "gold": [],
    }


def opening(rec: dict) -> str:
    first = next((t["text"] or "" for t in rec["turns"] if t["role"] == "user"), "")
    return hashlib.sha1(" ".join(first.split())[:500].encode()).hexdigest()


def build(args) -> None:
    hits = read_hits(args.hits)
    lists = set(json.loads(args.lists.read_text(encoding="utf-8"))) if args.lists else set()
    excluded = lists | {cid for cid, found in hits.items() if is_list(found)}
    a_ids = pick_a(hits, excluded, 2 * args.pool_a, args.seed)  # с запасом на повторы начала
    a_rank = {cid: n for n, cid in enumerate(a_ids)}
    a_recs, b_recs = {}, []
    with args.src.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cid = rec["id"]
            if cid in a_rank:
                a_recs[cid] = rec
            elif cid not in excluded:
                h = hashlib.sha1(f"{args.seed}:{cid}".encode()).hexdigest()
                b_recs.append((h, cid, line))
                if len(b_recs) > 40 * args.pool_b:  # держим только самые малые хеши
                    b_recs = sorted(b_recs)[: 4 * args.pool_b]
    seen: set[str] = set()
    out = []
    for cid in a_ids:
        rec = a_recs.get(cid)
        if rec is None or opening(rec) in seen:
            continue
        s = session(rec, "a", [v for _, v in hits[cid]])
        if s["session"]["messages"]:
            seen.add(opening(rec))
            out.append(s)
        if len(out) == args.pool_a:
            break
    n_a = len(out)
    for _, cid, line in sorted(b_recs):
        if cid in a_rank:
            continue
        rec = json.loads(line)
        if opening(rec) in seen:
            continue
        s = session(rec, "b", [])
        if s["session"]["messages"]:
            seen.add(opening(rec))
            out.append(s)
        if len(out) == n_a + args.pool_b:
            break
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for s in out:
            f.write(json.dumps(s) + "\n")  # ascii: в текстах есть U+2028, splitlines режет по нему
    labels = Counter()
    for s in out[:n_a]:
        cid = s["session"]["id"][3:]
        labels.update({label for label, _ in hits[cid] if label in STRONG})
    print(f"исключено списков {len(excluded)}; пул A {n_a}, пул B {len(out) - n_a}")
    print("метки в пуле A (диалогов):", dict(labels.most_common()))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--src", type=Path, required=True)
    b.add_argument("--hits", type=Path, required=True)
    b.add_argument("--lists", type=Path)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--pool-a", type=int, default=400)
    b.add_argument("--pool-b", type=int, default=400)
    b.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    build(args)


if __name__ == "__main__":
    main()
