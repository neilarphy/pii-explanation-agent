import json
import sys

from scripts.testset import build_row, main


def _raw(gold):
    return {
        "domain": "t",
        "session": {
            "id": "ts-t-1",
            "messages": [{"turn": 0, "direction": "in", "text": "Анна, позвоните Анне: 8 900 1"}],
        },
        "gold": gold,
    }


def test_offsets_are_computed_with_occurrence():
    row, errors = build_row(
        _raw([{"turn": 0, "text": "Ан", "type": "NAME", "cat": "pii", "occurrence": 2}]), 1
    )
    assert errors == []
    assert (row["gold"][0]["start"], row["gold"][0]["end"]) == (16, 18)


def test_errors_name_what_is_wrong():
    _, errors = build_row(
        _raw(
            [
                {"turn": 0, "text": "Ольга", "type": "NAME", "cat": "pii"},
                {"turn": 0, "text": "Анна", "type": "FIO", "cat": "maybe"},
            ]
        ),
        3,
    )
    assert len(errors) == 3
    assert "нет в реплике 0 дословно" in errors[0]


def test_build_writes_lf_only(tmp_path, monkeypatch):
    src, out = tmp_path / "draft.jsonl", tmp_path / "test.jsonl"
    raw = _raw([{"turn": 0, "text": "Анна", "type": "NAME", "cat": "pii"}])
    src.write_text(json.dumps(raw, ensure_ascii=False) + "\n", "utf-8")
    monkeypatch.setattr(sys, "argv", ["testset", "build", "--in", str(src), "--out", str(out)])
    assert main() == 0
    assert b"\r" not in out.read_bytes()
