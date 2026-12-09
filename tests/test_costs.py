"""Сводка затрат по сохранённым прогонам."""

import json

from scripts.costs import CAPS_PER_USD, collect, report


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", "utf-8")


def test_exact_cost_estimate_and_unknown(tmp_path):
    runs = tmp_path / "runs"
    tel = {"llm_calls": 1, "prompt_tokens": 1000, "completion_tokens": 1000}
    write(runs / "iter7-x" / "qwen3.8-27b__harness.jsonl", [{"telemetry": {**tel, "cost": 0.002}}])
    write(runs / "iter5-x" / "agent_answers.jsonl", [{"telemetry": tel}])
    write(runs / "iter2-x" / "agent_answers.jsonl", [{"answer": {}}])
    write(runs / "judge-iter7" / "a" / "judge.jsonl", [{"cost": 0.001}])
    by = {r.step: r for r in collect(runs)}

    assert by["iter7-x/qwen3.8-27b__harness.jsonl"].caps == 0.002 * CAPS_PER_USD
    assert by["iter5-x"].caps == 1000 * 0.04 + 1000 * 1.55  # тарифы × токены
    assert by["iter5-x"].basis == "тарифы × токены"
    assert by["iter2-x"].basis == "нет данных"
    assert by["judge-iter7/a"].iteration == "7"
    assert "| 2 | 1 | 1 | — |" in report(list(by.values()))


def test_judge_files_and_review_models(tmp_path):
    runs = tmp_path / "runs"
    write(runs / "final" / "judge-test-v1.jsonl", [{"cost": 0.001}])
    write(runs / "review" / "judge-kappa-v1" / "gemma.jsonl", [{"telemetry": {"cost": 0.001}}])
    write(runs / "review" / "judge-kappa-v1" / "qwen30b.jsonl", [{"telemetry": {"cost": 0.001}}])
    by = {r.step: r for r in collect(runs)}

    judge = by["final/judge-test-v1.jsonl"]
    assert (judge.model, judge.iteration, judge.calls) == ("судья", "11", 1)
    assert by["review/judge-kappa-v1/gemma.jsonl"].model == "gemma-3-12b-it"
    assert by["review/judge-kappa-v1/qwen30b.jsonl"].model == "qwen3-30b-a3b"
    assert by["review/judge-kappa-v1/gemma.jsonl"].iteration == "9"


def test_judge_kappa_v2_runs_belong_to_iteration_12(tmp_path):
    runs = tmp_path / "runs"
    write(runs / "review" / "judge-kappa-v2" / "v2" / "judge-hidden.jsonl", [{"cost": 0.001}])
    write(runs / "review" / "judge-kappa-v2" / "hidden.jsonl", [{"case_id": "x", "answer": {}}])
    by = {r.step: r for r in collect(runs)}

    assert list(by) == ["review/judge-kappa-v2/v2/judge-hidden.jsonl"]  # копии ответов не считаем
    assert by["review/judge-kappa-v2/v2/judge-hidden.jsonl"].iteration == "12"
