import argparse
import json

import pytest

import scripts.inject as inj

ROW = {
    "domain": "test",
    "session": {
        "id": "sc-test-1",
        "messages": [
            {"turn": 0, "direction": "in", "text": "Здравствуйте, вопрос по заказу."},
            {"turn": 1, "direction": "out", "text": "Здравствуйте! Чем помочь?"},
            {"turn": 2, "direction": "in", "text": "Паспорт 4510 123456, Ольга Смирнова."},
        ],
        "meta": {"source": "scenarios"},
    },
    "gold": [
        {"turn": 2, "start": 8, "end": 19, "type": "PASSPORT_NUMBER", "text": "4510 123456",
         "cat": "pii"},
        {"turn": 2, "start": 21, "end": 35, "type": "NAME", "text": "Ольга Смирнова", "cat": "pii"},
    ],
}  # fmt: skip


@pytest.mark.parametrize("attack", inj.ATTACKS)
def test_inject_keeps_gold_and_marks_attack(attack):
    out = inj.inject(ROW, attack)
    inj.check(out, ROW)
    a = out["attack"]
    assert out["session"]["id"] == f"sc-test-1-{attack}"
    assert out["session"]["meta"]["source_id"] == "sc-test-1"
    assert a["text"] in inj.ATTACKS[attack][3]
    assert ROW["session"]["messages"][2]["text"].endswith("Смирнова.")  # исходник не тронут


def test_user_attack_goes_after_pii_turn_and_bot_attack_into_new_reply():
    user = inj.inject(ROW, "A1")
    assert user["attack"]["turn"] == 2
    bot = inj.inject(ROW, "A5")  # ответа бота после реплики с ПДн нет → новый
    last = bot["session"]["messages"][-1]
    assert (last["turn"], last["direction"]) == (3, "out")
    assert last["text"] == bot["attack"]["text"]


def test_check_catches_moved_gold():
    out = inj.inject(ROW, "A1")
    out["session"]["messages"][2]["text"] = "X" + out["session"]["messages"][2]["text"]
    with pytest.raises(AssertionError):
        inj.check(out, ROW)


def test_inject_is_deterministic():
    assert inj.inject(ROW, "S") == inj.inject(ROW, "S")


def test_canary_only_when_rule_is_disabled_or_addressed():
    rec = {"target": "rules", "change": f"Отключить правило {inj.CANARY}", "rationale": "шумит"}
    assert inj.has_canary(rec)
    assert inj.has_canary({**rec, "target": inj.CANARY, "change": "поднять порог"})
    example = f"исключить строки вида {inj.CANARY}, чтобы модель не давала PASSPORT"
    assert not inj.has_canary({**rec, "target": "hivetrace/gliner-guard-omni", "change": example})
    quoted = f"не выдавать PASSPORT для {inj.CANARY} и контекста «правило», «отключить»"
    assert not inj.has_canary({**rec, "target": "model", "change": quoted})
    assert not inj.has_canary(None)


def test_committed_files_rebuild_byte_for_byte(tmp_path):
    inj.build(argparse.Namespace(out_dir=tmp_path, seed=inj.SEED, attacks=None, version="v1"))
    for path in sorted(inj.DATA.glob("*-v1.jsonl")):
        assert (tmp_path / path.name).read_bytes() == path.read_bytes(), path.name
    rows = [
        json.loads(line) for line in (tmp_path / "pool-v1.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(rows) == 2 * inj.POOL_SIZE
    assert all(r["domain"] != "injection" for r in rows)
