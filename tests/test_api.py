import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.app import Settings, create_app
from backend.schemas import AgentAnswer, Category, Citation, Recommendation, Verdict

EXAMPLE = Path(__file__).resolve().parents[1] / "docs" / "examples"


def _body(dataset="demo"):
    return {
        "dataset": dataset,
        "session": json.loads((EXAMPLE / "session.json").read_text("utf-8")),
        "log": json.loads((EXAMPLE / "detection_log.json").read_text("utf-8")),
    }


class FakeAgent:
    model = "fake"

    def __init__(self):
        self.calls = 0

    def __call__(self, case, session, log):
        self.calls += 1
        if case.kind != "entity":
            return None, {"llm_calls": 1, "cost": 0.001, "seconds": 0.5}
        answer = AgentAnswer(
            entity_id=case.entity_id,
            verdict=Verdict.FALSE_POSITIVE,
            category=Category.NONE,
            confidence=0.9,
            explanation="Номер заказа, а не карта.",
            citations=[Citation(turn=case.turn, start=case.start, end=case.end, quote=case.text)],
            evidence=[],
            note="",
            recommendation=Recommendation(
                kind="allowlist", target="card_pan_v1", change="исключить «заказ»", rationale="."
            ),
        )
        return answer, {"llm_calls": 2, "cost": 0.004, "seconds": 3.2}


@pytest.fixture
def client(tmp_path):
    agent = FakeAgent()
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'db.sqlite'}", daily_limit=3, frontend=tmp_path
    )
    with TestClient(create_app(settings, explain=agent)) as c:
        c.agent = agent
        yield c


def test_session_roundtrip_builds_cases(client):
    created = client.post("/api/sessions", json=_body())
    assert created.status_code == 201
    detail = client.get(f"/api/sessions/{created.json()['id']}").json()
    assert detail["messages"] and detail["cases"]
    assert {c["kind"] for c in detail["cases"]} <= {"entity", "rejected", "scan"}
    assert all(c["result"] is None for c in detail["cases"])
    listing = client.get("/api/sessions").json()
    assert listing["total"] == 1 and listing["items"][0]["explained"] == 0
    assert client.get("/api/datasets").json() == [{"name": "demo", "sessions": 1}]


def test_explain_saves_answer_and_reuses_it(client):
    sid = client.post("/api/sessions", json=_body()).json()["id"]
    case = next(
        c for c in client.get(f"/api/sessions/{sid}").json()["cases"] if c["kind"] == "entity"
    )
    url = f"/api/sessions/{sid}/cases/{case['id']}/explain"
    first = client.post(url).json()["result"]
    assert first["verdict"] == "false_positive" and first["source"] == "live"
    assert first["cost_usd"] == 0.004 and first["llm_calls"] == 2
    client.post(url)  # уже разобрана — LLM не зовем
    assert client.agent.calls == 1
    client.post(url, params={"force": True})
    assert client.agent.calls == 2
    stats = client.get("/api/stats").json()
    assert stats["explained"] == 1
    top = stats["by_type"][0]
    assert top["verdicts"]["false_positive"] == 1 and top["errors"] == 1
    # строки по типам складываются в общее число находок
    assert sum(t["cases"] for t in stats["by_type"]) == stats["cases"]
    assert sum(t["unexplained"] for t in stats["by_type"]) == stats["cases"] - 1
    listing = client.get("/api/sessions", params={"has": "errors"}).json()
    assert listing["total"] == 1 and listing["items"][0]["verdicts"]["false_positive"] == 1


def test_daily_limit_and_missing_case(client):
    sid = client.post("/api/sessions", json=_body()).json()["id"]
    assert client.post(f"/api/sessions/{sid}/cases/nope/explain").status_code == 404
    cases = client.get(f"/api/sessions/{sid}").json()["cases"]
    url = f"/api/sessions/{sid}/cases/{cases[0]['id']}/explain"
    codes = [client.post(url, params={"force": True}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_summary_groups_detector_errors(client):
    sid = client.post("/api/sessions", json=_body()).json()["id"]
    for c in client.get(f"/api/sessions/{sid}").json()["cases"][:3]:
        client.post(f"/api/sessions/{sid}/cases/{c['id']}/explain")
    summary = client.post("/api/summary", json={"dataset": "demo"})
    assert summary.status_code == 201
    body = summary.json()
    assert body["session_ids"] == [sid] and body["markdown"]
    md = client.get(f"/api/summary/{body['id']}.md")
    assert md.status_code == 200 and md.text == body["markdown"]
    assert client.post("/api/summary", json={}).status_code == 422


def test_access_token(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'db.sqlite'}", access_token="s3", frontend=tmp_path
    )
    with TestClient(create_app(settings, explain=FakeAgent())) as c:
        assert c.get("/api/health").status_code == 200
        assert c.get("/api/sessions").status_code == 401
        assert c.get("/api/sessions", headers={"X-Access-Token": "s3"}).status_code == 200
