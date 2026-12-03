"""Выборка и продолжение прогона scripts.run_set."""

import json
from types import SimpleNamespace

from scripts.run_set import done_ids, select


def item(verdict, i):
    return (verdict, "pii", "d", None, None, SimpleNamespace(id=f"{verdict}-{i}"))


def test_select_per_class_is_stable_and_capped():
    items = [item("true_pii", i) for i in range(10)] + [item("no_issue", i) for i in range(3)]
    picked = select(items, per_class=4, seed=0)
    assert sum(x[0] == "true_pii" for x in picked) == 4
    assert sum(x[0] == "no_issue" for x in picked) == 3
    assert [x[5].id for x in picked] == [x[5].id for x in select(items, per_class=4, seed=0)]
    assert select(items, per_class=0, seed=0) == items


def test_done_ids_retries_errors(tmp_path):
    path = tmp_path / "a.jsonl"
    assert done_ids(path) == set()
    rows = [{"case_id": "a", "got": "true_pii"}, {"case_id": "b", "got": "ошибка"}]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    assert done_ids(path) == {"a"}


def test_second_run_on_same_out_is_refused(tmp_path):
    import pytest

    from scripts.run_set import exclusive

    out = tmp_path / "a.jsonl"
    with exclusive(out), pytest.raises(SystemExit, match="другой прогон"), exclusive(out):
        pass
    with exclusive(out):  # замок снят после первого прогона
        pass
    assert not (tmp_path / "a.jsonl.lock").exists()
