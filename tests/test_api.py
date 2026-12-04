import json
from pathlib import Path
from types import SimpleNamespace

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


class FlakyAgent(FakeAgent):
    """Первый вызов — сбой LLM (fail-open), дальше — как FakeAgent."""

    def __call__(self, case, session, log):
        self.calls += 1
        if self.calls == 1:
            from backend.agent.agent import fail_open

            return fail_open(case, "APITimeoutError: timeout"), {"failed": True}
        self.calls -= 1
        return super().__call__(case, session, log)


def test_fail_open_is_shown_but_not_cached(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'db.sqlite'}", daily_limit=5, frontend=tmp_path
    )
    agent = FlakyAgent()
    with TestClient(create_app(settings, explain=agent)) as c:
        sid = c.post("/api/sessions", json=_body()).json()["id"]
        case = next(
            x for x in c.get(f"/api/sessions/{sid}").json()["cases"] if x["kind"] == "entity"
        )
        url = f"/api/sessions/{sid}/cases/{case['id']}/explain"
        failed = c.post(url).json()["result"]
        assert failed["source"] == "fail_open" and failed["verdict"] == "uncertain"
        # находка с ответом-заглушкой не считается разобранной
        assert c.get("/api/stats").json()["explained"] == 0
        assert c.get("/api/sessions").json()["items"][0]["explained"] == 0
        # но человеку она видна: в фильтре «не уверен» и в сводке «Нужен человек»
        listed = c.get("/api/sessions", params={"has": "uncertain"}).json()["items"]
        assert [s["id"] for s in listed] == [sid] and listed[0]["failed"] == 1
        summary = c.post("/api/summary", json={"dataset": "demo"}).json()
        assert summary["explained"] == 0 and "## Нужен человек (1)" in summary["markdown"]
        # сбой тратит лимит: вызов мог потратить токены
        assert c.get("/api/health").json()["live_today"] == 1
        # повторный «Объясни» без force снова зовет агента
        retried = c.post(url).json()["result"]
        assert agent.calls == 2 and retried["source"] == "live"
        assert c.get("/api/stats").json()["explained"] == 1
        c.post(url)  # теперь ответ живой — не зовем
        assert agent.calls == 2


def test_harness_explainer_marks_llm_failure():
    from backend.api.app import HarnessExplainer

    class Broken:
        def explain(self, case, session, log):
            raise TimeoutError("LLM не ответил")

    explainer = HarnessExplainer(model="m")
    explainer._harness = Broken()
    case = SimpleNamespace(kind="entity", entity_id="e1", candidates=())
    answer, telemetry = explainer(case, None, None)
    assert telemetry == {"failed": True}
    assert answer.verdict.value == "uncertain" and answer.confidence == 0.0


def test_server_refuses_to_start_without_token(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'db.sqlite'}", frontend=tmp_path, allow_no_token=False
    )
    with pytest.raises(RuntimeError, match="ACCESS_TOKEN"):
        create_app(settings, explain=FakeAgent())


def test_settings_from_env_require_token(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.api.app.load_env_file", lambda: None)
    monkeypatch.delenv("ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("ALLOW_NO_TOKEN", raising=False)
    assert Settings.from_env().allow_no_token is False
    monkeypatch.setenv("ALLOW_NO_TOKEN", "1")
    assert Settings.from_env().allow_no_token is True


def test_wrong_token_is_rejected(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'db.sqlite'}", access_token="s3", frontend=tmp_path
    )
    with TestClient(create_app(settings, explain=FakeAgent())) as c:
        assert c.get("/api/sessions", headers={"X-Access-Token": "s4"}).status_code == 401
        assert c.get("/api/sessions", headers={"X-Access-Token": "s"}).status_code == 401


def test_service_llm_client_gets_timeout_and_token_cap(monkeypatch):
    import openai

    from backend.agent import llm

    made = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            made.update(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            made["create"] = kwargs
            message = SimpleNamespace(content="ok", tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(llm, "load_env_file", lambda: None)
    monkeypatch.setenv("LLM_API_KEY", "k")
    chat = llm.chat_from_env("m", timeout=300.0, max_retries=1, max_tokens=24_000)
    assert chat([{"role": "user", "content": "x"}], None).text == "ok"
    assert made["timeout"] == 300.0 and made["max_retries"] == 1
    assert made["create"]["max_tokens"] == 24_000
    # оценка лимитов не задает: значения библиотеки, без потолка токенов
    made.clear()
    llm.chat_from_env("m")([{"role": "user", "content": "x"}], None)
    assert "timeout" not in made and "max_retries" not in made
    assert "max_tokens" not in made["create"]


def test_bulk_load_inserts_sessions_before_answers(tmp_path):
    """Как load_demo: много сессий с ответами в одной транзакции. Внешние ключи проверяются."""
    from backend.agent.cases import build_cases
    from backend.api import store
    from backend.api.db import AnswerRow, SessionRow, init_db, make_engine
    from backend.schemas import DetectionLog, Session

    body = _body()
    make_db = init_db(make_engine(f"sqlite:///{tmp_path / 'db.sqlite'}"))
    with make_db() as db:
        for i in range(3):
            session = Session.model_validate({**body["session"], "id": f"s{i}"})
            log = DetectionLog.model_validate(body["log"])
            store.add_session(db, "demo", session, log)
            case = build_cases(log, session)[0]
            store.add_answer(db, session.id, case, None, source="demo", model="fake")
        db.commit()
        assert db.query(SessionRow).count() == 3 and db.query(AnswerRow).count() == 3
