"""Сводка по N сессиям из ответов агента → summary.json и задача summary.md для Claude Code.

    uv run python -m scripts.summary --answers runs/iter7-scenarios/agent_answers.jsonl \
        --logs runs/detector/scenarios-v1.jsonl --out runs/iter7-scenarios

Несколько наборов сразу — несколько файлов в --answers и --logs (пакет для детектора v6):

    uv run python -m scripts.summary --out runs/summary-dev-v5 \
        --answers runs/v5-dev/scenarios-v1.jsonl runs/v5-dev/redmadrobot.jsonl \
        --logs runs/detector-v5/scenarios-v1.jsonl runs/detector-v5/redmadrobot.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

from backend.agent.summary import Finding, build_summary
from backend.schemas import AgentAnswer
from scripts.judge import _CASE_ID, find_case, load_context


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--answers", type=Path, nargs="+", required=True)
    parser.add_argument("--logs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    context = {}
    for logs in args.logs:
        context.update(load_context(logs))
    lines = [line for path in args.answers for line in path.read_text("utf-8").splitlines()]
    findings = []
    for line in lines:
        row = json.loads(line)
        if row["got"] == "ошибка":
            continue
        case, _, _ = find_case(row["case_id"], context)
        answer = AgentAnswer.model_validate(row["answer"]) if row.get("answer") else None
        findings.append(Finding(_CASE_ID.match(row["case_id"])["session"], case, answer))

    summary = build_summary(findings)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(summary.model_dump_json(indent=2) + "\n", "utf-8")
    (args.out / "summary.md").write_text(summary.markdown + "\n", "utf-8")
    print(summary.markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
