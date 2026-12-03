"""Стресс-тест длинных диалогов: нейтральный текст, удлинение реплик со сдвигом офсетов."""

import random

from scripts import stress as st

RECORD = {
    "domain": "test",
    "session": {
        "id": "s1",
        "messages": [
            {"turn": 0, "direction": "in", "text": "Здравствуйте, мой телефон 89162045518."},
            {"turn": 1, "direction": "out", "text": "Спасибо, записал."},
        ],
    },
    "log": {
        "session_id": "s1",
        "profile": "test",
        "policy_version": "1",
        "model": {"id": "ner", "emit_threshold": 0.3, "accept_threshold": 0.6, "labels": ["PHONE"]},
        "rules": [],
        "entities": [
            {
                "id": "s1-t0-e1",
                "turn": 0,
                "start": 26,
                "end": 37,
                "text": "89162045518",
                "type": "PHONE",
                "candidate_ids": ["s1-t0-c1"],
            }
        ],
        "candidates": [
            {
                "id": "s1-t0-c1",
                "turn": 0,
                "start": 26,
                "end": 37,
                "text": "89162045518",
                "type": "PHONE",
                "source": "model",
                "decision": "accepted",
                "reason": "model_threshold_passed",
                "entity_id": "s1-t0-e1",
                "score": 0.99,
            }
        ],
    },
    "gold": [
        {
            "turn": 0,
            "start": 26,
            "end": 37,
            "type": "PHONE_NUMBER",
            "text": "89162045518",
            "cat": "pii",
        }
    ],
}
POOL = [
    "Вулкан — геологическое образование на поверхности коры планеты.",
    "Ледники медленно движутся под действием собственной тяжести.",
    "Почва образуется при взаимодействии горных пород, климата и организмов.",
]


def test_clean_rejects_what_could_be_pii():
    assert st.clean("Ледники медленно движутся под действием собственной тяжести.")
    assert not st.clean(
        "Звоните: восемь девять один шесть два ноль четыре пять пять один восемь, ждем вас."
    )
    assert not st.clean("В 1991 году извержение длилось почти месяц, по оценкам ученых.")
    assert not st.clean("Это открытие сделал Иван Петров, работавший в лаборатории.")
    assert not st.clean("коротко")


def test_pad_is_long_enough_and_deterministic():
    text = st.pad(300, POOL, random.Random(1))
    assert len(text) >= 300
    assert text == st.pad(300, POOL, random.Random(1))
    assert st.pad(0, POOL, random.Random(1)) == ""


def test_stretch_shifts_offsets_and_keeps_findings():
    long, shift = st.stretch(RECORD, 1000, POOL, seed=0)
    assert set(shift) == {0}  # удлинена только реплика с находкой
    text = long["session"]["messages"][0]["text"]
    assert len(text) >= 1000
    e = long["log"]["entities"][0]
    assert text[e["start"] : e["end"]] == "89162045518"
    g = long["gold"][0]
    assert text[g["start"] : g["end"]] == "89162045518"
    assert long["session"]["messages"][1]["text"] == "Спасибо, записал."
    assert st.signature(long, shift) == st.signature(RECORD, {})
    assert RECORD["log"]["entities"][0]["start"] == 26  # исходная запись не тронута
