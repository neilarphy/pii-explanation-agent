"""Сравнение двух версий детектора: счет ошибок по адресатам и отчет на синтетических логах."""

import json
import sys

from backend.schemas import (
    Candidate,
    DetectionLog,
    Entity,
    Message,
    ModelConfig,
    RuleConfig,
    Session,
)
from evaluation.pii_bench import GoldSpan, gold_to_json
from scripts import detector_compare
from scripts.detector_compare import (
    CODE_ONLY,
    NOBODY,
    Errors,
    addressee_errors,
    addressee_rows,
    pair,
    worse,
)

MODEL = ModelConfig(id="ner", emit_threshold=0.2, accept_threshold=0.5, labels=["PERSON"])
CARD_RULE = RuleConfig(id="card_pan_v1", type="PAYMENT_CARD", pattern=r"\d{16}", validator="luhn")
TEXT = "Карта 4276123456789014, звонить Анне"
CARD = (6, 22)
NAME = (32, 36)


def session(text: str = TEXT, sid: str = "s") -> Session:
    return Session(id=sid, messages=[Message(turn=0, direction="in", text=text)])


def candidate(cid, span, pii_type, source, accepted, rule_id=None) -> Candidate:
    reasons = {
        ("model", True): "model_threshold_passed",
        ("model", False): "below_model_threshold",
        ("regex", True): "rule_passed",
        ("regex", False): "checksum_failed",
    }
    return Candidate(
        id=cid,
        turn=0,
        start=span[0],
        end=span[1],
        text=TEXT[span[0] : span[1]],
        type=pii_type,
        source=source,
        decision="accepted" if accepted else "rejected",
        reason=reasons[source, accepted],
        entity_id=f"e-{cid}" if accepted else None,
        score=0.9 if accepted else 0.3,
        rule_id=rule_id,
    )


def log(*candidates: Candidate, profile: str = "v1", rules=(CARD_RULE,)) -> DetectionLog:
    entities = [
        Entity(
            id=c.entity_id,
            turn=c.turn,
            start=c.start,
            end=c.end,
            text=c.text,
            type=c.type,
            candidate_ids=[c.id],
        )
        for c in candidates
        if c.decision == "accepted"
    ]
    return DetectionLog(
        session_id="s",
        profile=profile,
        policy_version="1",
        model=MODEL,
        rules=list(rules),
        entities=entities,
        candidates=list(candidates),
    )


def gold(*spans: tuple[tuple[int, int], str], cat: str | None = None) -> tuple[GoldSpan, ...]:
    return tuple(GoldSpan(0, s, e, t, TEXT[s:e], cat) for (s, e), t in spans)


def test_false_positive_goes_to_rule_that_accepted():
    # тестовая карта: эталон говорит «не ПДн», правило ее приняло
    detection = log(candidate("c1", CARD, "PAYMENT_CARD", "regex", True, "card_pan_v1"))
    errors = addressee_errors(
        [(session(), detection, gold((CARD, "BANK_CARD_NUMBER"), cat="none"))]
    )
    assert errors.accepted == 1
    assert errors.correct == 0
    assert errors.false_positive == 1
    assert errors.by_fp == {"card_pan_v1": 1}
    assert errors.missed == 0


def test_entity_accepted_by_model_and_rule_counts_for_both():
    model = candidate("c1", CARD, "PAYMENT_CARD", "model", True)
    rule = candidate("c2", CARD, "PAYMENT_CARD", "regex", True, "card_pan_v1")
    entity = Entity(
        id="e-c1",
        turn=0,
        start=CARD[0],
        end=CARD[1],
        text=model.text,
        type="PAYMENT_CARD",
        candidate_ids=["c1", "c2"],
    )
    detection = log(model, rule).model_copy(update={"entities": [entity]})
    errors = addressee_errors([(session(), detection, ())])
    assert errors.false_positive == 1  # находка одна
    assert errors.by_fp == {"ner": 1, "card_pan_v1": 1}


def test_miss_goes_to_who_rejected():
    detection = log(candidate("c1", NAME, "PERSON", "model", False))
    errors = addressee_errors([(session(), detection, gold((NAME, "NAME")))])
    assert errors.missed == 1
    assert errors.by_missed == {"ner": 1}
    assert errors.accepted == 0


def test_miss_without_detector_split_into_code_and_nobody():
    # карту детектор не видел, ее нашел код агента (Луна); имя не нашел никто
    errors = addressee_errors(
        [(session(), log(), gold((CARD, "BANK_CARD_NUMBER"), (NAME, "NAME")))]
    )
    assert errors.by_missed == {CODE_ONLY: 1, NOBODY: 1}
    assert errors.missed == 2


def test_ambiguous_entity_is_neither_error_nor_correct():
    detection = log(candidate("c1", CARD, "PAYMENT_CARD", "regex", True, "card_pan_v1"))
    errors = addressee_errors(
        [(session(), detection, gold((CARD, "BANK_CARD_NUMBER"), cat="ambiguous"))]
    )
    assert (errors.uncertain, errors.correct, errors.false_positive, errors.missed) == (1, 0, 0, 0)


def test_rows_sorted_by_old_errors_and_worse_marks_new_rule():
    old = Errors()
    old.by_fp.update({"ner": 5})
    old.by_missed.update({"ner": 3, NOBODY: 4})
    old.by_accepted.update({"ner": 10})
    new = Errors()
    new.by_fp.update({"ner": 2, "inn_ru_v1": 3})
    new.by_missed.update({"ner": 1, NOBODY: 6})
    new.by_accepted.update({"ner": 8, "inn_ru_v1": 4})

    rows = addressee_rows(old, new)
    assert [r.who for r in rows] == ["ner", NOBODY, "inn_ru_v1"]
    assert rows[0].fp == (5, 2)
    assert rows[0].missed == (3, 1)
    assert rows[2].accepted == (0, 4)

    old.false_positive, old.missed = 5, 7
    new.false_positive, new.missed = 4, 7
    assert worse(rows, {"ner"}, old, new) == [
        f"`{NOBODY}`: пропусков 4 → 6 (всего по набору пропусков 7 → 7)",
        "`inn_ru_v1` (новое): ложных 0 → 3 (всего по набору ложных 5 → 4)",
    ]


def write_log(path, detection: DetectionLog, spans: tuple[GoldSpan, ...], sids=("s",)) -> None:
    records = [
        {
            "domain": "d",
            "session": session(sid=sid).model_dump(mode="json"),
            "log": detection.model_copy(update={"session_id": sid}).model_dump(mode="json"),
            "gold": gold_to_json(spans),
        }
        for sid in sids
    ]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), "utf-8")


def test_pair_uses_common_sessions_and_new_gold(tmp_path):
    old_path, new_path = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    # в старом логе лишняя сессия и другой эталон: имя без карты
    write_log(old_path, log(), gold((NAME, "NAME")), sids=("s", "extra"))
    write_log(new_path, log(profile="v2"), gold((NAME, "NAME"), (CARD, "BANK_CARD_NUMBER")))
    old, new, notes = pair(old_path, new_path)
    assert [s.id for s, _, _ in old] == [s.id for s, _, _ in new] == ["s"]
    assert old[0][1].profile == "v1"
    assert old[0][2] == new[0][2]  # эталон — из нового лога
    assert len(new[0][2]) == 2
    assert notes == [
        "сессий в старом логе 2, в новом 1; сравниваются 1 общих",
        "эталон в старом логе другой (сессий: 1) — взят из нового",
    ]


def test_report_end_to_end(tmp_path, monkeypatch):
    spans = gold((NAME, "NAME"))
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    # было: имя отклонила модель, карту приняло правило (ложное); стало: имя принято, карта — нет
    write_log(
        old_dir / "scenarios-v1.jsonl",
        log(
            candidate("c1", NAME, "PERSON", "model", False),
            candidate("c2", CARD, "PAYMENT_CARD", "regex", True, "card_pan_v1"),
        ),
        spans,
    )
    write_log(
        new_dir / "scenarios-v1.jsonl",
        log(
            candidate("c1", NAME, "PERSON", "model", True),
            candidate("c2", CARD, "PAYMENT_CARD", "regex", False, "card_pan_v1"),
            profile="v2",
        ),
        spans,
    )
    write_log(old_dir / "hidden-v1.jsonl", log(), spans)  # в новой папке нет — пропуск
    out = tmp_path / "report.md"
    monkeypatch.setattr(
        sys, "argv", ["x", "--old", str(old_dir), "--new", str(new_dir), "--out", str(out)]
    )
    assert detector_compare.main() == 0

    text = out.read_text("utf-8")
    assert "- было: `v1`" in text and "- стало: `v2`" in text
    assert "| свои сценарии | профиль | 1 | 0.00 | 1.00 |" in text
    assert "| `ner` | 0 → 1 | 0 | 0 | 0 | 1 | 0 | -1 |" in text
    assert "| `card_pan_v1` | 1 → 0 | 1 | 0 | -1 | 0 | 0 | 0 |" in text
    assert "hidden-v1: нет" in text
    worse_part = text.split("## Что стало хуже")[1].split("## F1")[0]
    assert "- нет" in worse_part
