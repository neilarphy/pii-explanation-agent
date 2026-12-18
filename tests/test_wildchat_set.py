"""Сборка wildchat-ru: списки исключаются, редкие метки не тонут, в сессии — только куски с находками."""

from scripts import wildchat_set as w


def test_is_list():
    assert w.is_list([("FIO_FULL", f"x{i}") for i in range(20)])
    assert w.is_list([("EMAIL", f"e{i}") for i in range(10)])
    assert not w.is_list([("FIO_FULL", "a"), ("PHONE_MOBILE", "b")])


def test_pick_a_round_robin_and_excluded():
    hits = {f"f{i}": [("FIO_FULL", "x")] for i in range(10)}
    hits["card"] = [("CARD", "4111"), ("FIO_FULL", "y")]
    hits["skip"] = [("PASSPORT", "1")]
    hits["weak"] = [("FIO_INITIALS", "z")]
    out = w.pick_a(hits, excluded={"skip"}, k=2, seed=0)
    assert out[0] == "card" and len(out) == 2  # самая редкая метка — первой
    assert "skip" not in out and "weak" not in out


def test_session_keeps_user_chunks_with_values():
    rec = {
        "id": "1",
        "turns": [
            {"role": "user", "text": "привет"},
            {"role": "assistant", "text": "Иван Петров"},
            {"role": "user", "text": "a" * w.CHUNK + "Иван Петров"},
        ],
    }
    s = w.session(rec, "a", ["Иван Петров"])
    assert [m["text"] for m in s["session"]["messages"]] == ["Иван Петров"]
    assert s["domain"] == "wildchat-a" and s["gold"] == []
    b = w.session(rec, "b", [])
    assert len(b["session"]["messages"]) == 3  # «привет» + два куска длинной реплики
