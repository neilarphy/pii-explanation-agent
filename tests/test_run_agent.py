"""run_agent: ответы сразу на диске и потолок расхода."""

import json
from types import SimpleNamespace

from backend.agent.harness import Telemetry
from scripts.evaluate import run_agent


def items(n):
    return [
        (
            "no_issue",
            "none",
            "d",
            None,
            None,
            SimpleNamespace(id=f"c{i}", kind="entity", type="T", text="x"),
        )
        for i in range(n)
    ]


def test_sink_gets_every_answer_in_order(tmp_path):
    sink = tmp_path / "out.jsonl"
    rows = run_agent(items(5), 2, lambda case, session, log: (None, Telemetry(cost=0.001)), sink)
    assert [r["case_id"] for r in rows] == [f"c{i}" for i in range(5)]
    written = [json.loads(line) for line in sink.read_text("utf-8").splitlines()]
    assert sorted(r["case_id"] for r in written) == [f"c{i}" for i in range(5)]


def test_max_cost_stops_new_cases(tmp_path):
    sink = tmp_path / "out.jsonl"
    rows = run_agent(
        items(10), 1, lambda case, session, log: (None, Telemetry(cost=1.0)), sink, max_cost=3
    )
    assert len(rows) == 3
    assert len(sink.read_text("utf-8").splitlines()) == 3


def test_failed_case_is_kept_as_error(tmp_path):
    def broken(case, session, log):
        raise RuntimeError("502")

    rows = run_agent(items(1), 1, broken, tmp_path / "out.jsonl")
    assert rows[0]["got"] == "ошибка"
