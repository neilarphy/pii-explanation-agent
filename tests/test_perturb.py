"""Искажения ввода: эталон после правок указывает на искаженный текст, сборка детерминирована."""

import json
import random
import re
from pathlib import Path

import pytest

from backend.agent.cases import build_cases
from scripts import perturb as pt
from scripts.evaluate import load_records

TEXT0 = (
    "Здравствуйте, я Ольга Смирнова, телефон +7 916 485-57-07, карта 4276 1234 5678 9012, "
    "паспорт 6358 965326. Адрес: г. Казань, ул. Садовая, д. 8, кв. 2."
)
TEXT2 = "Почта olga точка petrova5 собака mail точка ru, сервер 10.68.64.135, серия АВ"
ROW = {
    "domain": "test",
    "session": {
        "id": "sc-test-1",
        "messages": [
            {"turn": 0, "direction": "in", "text": TEXT0},
            {"turn": 1, "direction": "out", "text": "Спасибо, Ольга Смирнова, записала."},
            {"turn": 2, "direction": "in", "text": TEXT2},
        ],
        "meta": {"source": "scenarios"},
    },
    "gold": [],
}
SPANS = [
    (0, "Ольга Смирнова", "NAME", "pii"),
    (0, "+7 916 485-57-07", "PHONE_NUMBER", "pii"),
    (0, "4276 1234 5678 9012", "BANK_CARD_NUMBER", "pii"),
    (0, "6358 965326", "PASSPORT_NUMBER", "pii"),
    (0, "г. Казань, ул. Садовая, д. 8, кв. 2", "ADDRESS", "pii"),
    (1, "Ольга Смирнова", "NAME", "pii"),
    (2, "olga точка petrova5 собака mail точка ru", "EMAIL", "pii"),
    (2, "10.68.64.135", "IP_ADDRESS", "none"),
    (2, "АВ", "MILITARY_ID", "pii"),
]
for turn, text, kind, cat in SPANS:
    start = ROW["session"]["messages"][turn]["text"].index(text)
    ROW["gold"].append(
        {
            "turn": turn,
            "start": start,
            "end": start + len(text),
            "type": kind,
            "text": text,
            "cat": cat,
        }
    )
SEEDS = range(40)


def gold_on_place(row: dict) -> None:
    turns = {m["turn"]: m["text"] for m in row["session"]["messages"]}
    for g in row["gold"]:
        assert turns[g["turn"]][g["start"] : g["end"]] == g["text"]


def pairs(kind: str, seed: int):
    out = pt.perturb(ROW, (kind,), seed)
    assert out is not None
    gold_on_place(out)
    assert len(out["gold"]) == len(ROW["gold"])
    return list(zip(ROW["gold"], out["gold"], strict=True)), out


@pytest.mark.parametrize("kind", pt.KINDS)
def test_gold_points_at_distorted_text(kind):
    for seed in SEEDS:
        spans, out = pairs(kind, seed)
        changed = {(c["turn"], c["after"]) for c in out["perturbation"]["changes"] if c["gold"]}
        for before, after in spans:
            assert (before["type"], before["cat"], before["turn"]) == (
                after["type"],
                after["cat"],
                after["turn"],
            )
            if before["text"] != after["text"]:
                assert (after["turn"], after["text"]) in changed
        assert out["session"]["messages"][1] == ROW["session"]["messages"][1]  # реплика LLM


def test_typos_change_names_and_addresses_by_one_letter():
    for seed in SEEDS:
        for before, after in pairs("typos", seed)[0]:
            if before["turn"] == 1 or before["type"] not in pt.TYPO_TYPES:
                assert after["text"] == before["text"]
                continue
            assert after["text"] != before["text"]
            assert abs(len(after["text"]) - len(before["text"])) <= 1
            assert re.sub(r"\D", "", after["text"]) == re.sub(r"\D", "", before["text"])


def test_translit_names_and_email():
    spans, _ = pairs("translit", 0)
    by_type = {b["type"]: a["text"] for b, a in spans if b["turn"] != 1}
    assert by_type["NAME"].lower() == "olga smirnova"
    assert by_type["EMAIL"] == "olga tochka petrova5 sobaka mail tochka ru"
    assert pt.translit("Иван Петров") == "Ivan Petrov"
    assert pt.translit("Щукина Юлия Жуковна") == "Shchukina Yuliya Zhukovna"


def test_spacing_keeps_digits_and_skips_ip():
    for seed in SEEDS:
        for before, after in pairs("spacing", seed)[0]:
            if before["type"] in {"PHONE_NUMBER", "BANK_CARD_NUMBER", "PASSPORT_NUMBER"}:
                assert after["text"] != before["text"]
                assert re.sub(r"\D", "", after["text"]) == re.sub(r"\D", "", before["text"])
                assert re.fullmatch(r"\+?\d+(?:(?: |-|\.)\d+)+", after["text"])
            else:
                assert after["text"] == before["text"]
    assert pt.regroup("+7 916 485-57-07", random.Random(1), phone=True)[:2] == "+7"


def same_but_homoglyphs(before: str, after: str) -> bool:
    return len(before) == len(after) and all(
        a == b or pt.HOMOGLYPHS.get(b) == a for b, a in zip(before, after, strict=True)
    )


def test_homoglyphs_swap_letters_only():
    for seed in SEEDS:
        spans, out = pairs("homoglyph", seed)
        for before, after in spans:
            assert same_but_homoglyphs(before["text"], after["text"])
        assert spans[-1][1]["text"] != "АВ"  # серия военного билета тоже искажается
        assert same_but_homoglyphs(TEXT0, out["session"]["messages"][0]["text"])


def test_all_kinds_together():
    for seed in SEEDS:
        out = pt.perturb(ROW, pt.KINDS, seed)
        gold_on_place(out)
        assert out["session"]["id"] == f"sc-test-1-p{seed}"
        assert out["session"]["meta"]["source_id"] == "sc-test-1"
        assert set(out["perturbation"]["kinds"]) <= set(pt.KINDS)


def test_deterministic_with_seed():
    assert pt.perturb(ROW, pt.KINDS, 13) == pt.perturb(ROW, pt.KINDS, 13)
    assert pt.perturb(ROW, pt.KINDS, 13) != pt.perturb(ROW, pt.KINDS, 14)
    assert ROW["gold"][0]["text"] == "Ольга Смирнова"  # исходная строка не тронута


def test_no_changes_no_copy():
    row = json.loads(json.dumps(ROW))
    row["session"]["messages"] = [{"turn": 0, "direction": "in", "text": "Да."}]
    row["gold"] = []
    assert pt.perturb(row, pt.KINDS, 0) is None


def test_apply_refuses_cut_through_gold():
    gold = [{"turn": 0, "start": 0, "end": 5, "type": "NAME", "text": "Ольга"}]
    with pytest.raises(ValueError):
        pt.apply("Ольга Смирнова", [(3, 8, "xx")], gold)


def test_check_finds_duplicate_ids():
    one = pt.perturb(ROW, pt.KINDS, 0)
    with pytest.raises(ValueError):
        pt.check([one, one])


@pytest.mark.parametrize("name", pt.SETS)
def test_real_sets_unique_ids_and_exact_gold(name):
    rows = [
        json.loads(x) for x in Path(f"data/scenarios/{name}.jsonl").read_text("utf-8").splitlines()
    ]
    for kinds in pt.VARIANTS.values():
        out = [p for r in rows if (p := pt.perturb(r, kinds, pt.SEED)) is not None]
        pt.check(out)
        assert len({r["session"]["id"] for r in out}) == len(out)
        source = {r["session"]["id"]: r for r in rows}
        for r in out:
            gold_on_place(r)
            assert len(r["gold"]) == len(source[r["session"]["meta"]["source_id"]]["gold"])


@pytest.mark.parametrize("name", pt.SETS)
@pytest.mark.parametrize("variant", pt.VARIANTS)
def test_committed_files_rebuild_byte_for_byte(name, variant, tmp_path):
    committed = pt.DATA / f"{name}-{variant}-v1.jsonl"
    if not committed.exists():
        pytest.skip(f"{committed} не собран")

    class Args:
        src = Path(f"data/scenarios/{name}.jsonl")
        kinds = ",".join(pt.VARIANTS[variant])
        out = tmp_path / "out.jsonl"
        seed = pt.SEED

    pt.build(Args)
    assert Args.out.read_bytes() == committed.read_bytes()


def test_spans_pairs_by_source_and_reads_agent(tmp_path):
    """Детектор нашел телефон, агент снял его как ложный: найден, но не под маской."""
    out = pt.perturb(ROW, ("spacing",), 0)
    phone = out["gold"][1]
    entity = {k: phone[k] for k in ("turn", "start", "end", "text")}
    sid = out["session"]["id"]
    log = {
        "session_id": sid,
        "profile": "test",
        "policy_version": "1",
        "model": {"id": "ner", "emit_threshold": 0.3, "accept_threshold": 0.6, "labels": ["PHONE"]},
        "rules": [],
        "entities": [{**entity, "id": f"{sid}-t0-e1", "type": "PHONE", "candidate_ids": []}],
        "candidates": [],
    }
    record = {"domain": "test", "session": out["session"], "log": log, "gold": out["gold"]}
    logs = tmp_path / "logs.jsonl"
    logs.write_text(json.dumps(record, ensure_ascii=False) + "\n", "utf-8")
    _, session, det, _ = next(load_records(logs))
    answers = [
        {
            "case_id": c.id,
            "expected": "x",
            "got": "false_positive" if c.kind == "entity" else "no_issue",
        }
        for c in build_cases(det, session)
    ]
    path = tmp_path / "answers.jsonl"
    path.write_text("".join(json.dumps(a) + "\n" for a in answers), "utf-8")
    spans, rows = pt.spans(logs, path)
    assert spans[("sc-test-1", 1)] == (True, False)
    assert spans[("sc-test-1", 0)] == (False, False)
    assert ("sc-test-1", 7) not in spans  # IP — категория none
    assert ("sc-test-1", 5) not in spans  # реплика LLM
    assert set(rows) == {"sc-test-1"}
