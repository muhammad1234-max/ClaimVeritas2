import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api.application import ApplicationService, route_new_run, submit_product
from app.api.groq_application import grounded_answer
from app.api.openrouter_application import (
    ENDPOINT_MODEL,
    HOST,
    MODEL,
    MODEL_ID,
    OpenRouterModel,
    OpenRouterService,
    exchange,
)
from app.api.owner import owner_session
from app.api.product_answer import Interpretation
from app.api.progress import admission
from app.api.schemas import RunResponse
from app.core.groq_tokens import ContextBudgetExceeded
from app.main import create_app
from app.workflow.graph import run_workflow
from app.workflow.groq_preparation import MAX_OUTPUT
from app.workflow.nodes import Nodes
from app.workflow.schemas import ClaimResult
from tests.workflow_support import TEXT, SyntheticTools, assessment

pytestmark = pytest.mark.allow_hosts(["127.0.0.1", "::1"])

INTERPRETATION = {
    "kind": "question",
    "target": "Document an assessment",
    "query": "assessment duty",
}


def response_for(content):
    return {
        "model": ENDPOINT_MODEL,
        "usage": {"prompt_tokens": 90, "completion_tokens": 40, "total_tokens": 130, "cost": 0},
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(content)},
            },
        ],
    }


def test_free_model_verifies_and_synthesizes_through_real_graph(monkeypatch):
    operations = []
    responses = iter(
        [
            INTERPRETATION,
            {"first_passage_id": 1, "second_passage_id": 0},
            {**assessment(), "direct": {"text": TEXT, "evidence_ids": ["e1"]}, "conditions": None},
        ]
    )

    def simulated(body):
        request = json.loads(body)
        assert request["model"] == MODEL
        assert request["provider"] == {
            "only": ["nvidia"],
            "allow_fallbacks": False,
            "require_parameters": True,
            "max_price": {"prompt": 0, "completion": 0, "request": 0},
        }
        assert "models" not in request and "tools" not in request
        assert request["max_tokens"] == MAX_OUTPUT
        assert request["stream"] is False
        shape = request["response_format"]
        assert shape["type"] == "json_schema"
        assert shape["json_schema"]["strict"] is True
        operations.append(shape["json_schema"]["name"])
        return 200, json.dumps(response_for(next(responses))).encode()

    monkeypatch.setattr(
        "app.api.groq_application.time", SimpleNamespace(sleep=lambda _: None, monotonic=lambda: 0)
    )
    original_windows = Nodes.windows

    def full_retrieval_windows(hits):
        # Model the large intermediate retrieval that compacted into a small provider request.
        return original_windows(hits) + [
            {"section_id": f"fixture:ANNEX_{index}", "start": 0, "text": TEXT * 60}
            for index in range(14)
        ]

    monkeypatch.setattr(Nodes, "windows", staticmethod(full_retrieval_windows))
    model = OpenRouterModel(simulated)
    service = OpenRouterService(None)
    result = run_workflow(
        "Do I need a documented assessment?", model, SyntheticTools(), limits=service.limits
    )
    atomic = ClaimResult.model_validate_json(json.dumps(result["atomic_results"][0]))
    assert atomic.machine_verdict == "SUPPORTED"
    assert atomic.evidence[0].citation.quote == TEXT
    assert grounded_answer(result, atomic).direct.evidence_ids == ["e1"]
    assert operations == ["Decomposition", "Selection", "Assessment"]
    receipt = service.validate_provider_audit(result["provider_audit"])
    assert receipt["provider"] == "openrouter" and receipt["model"] == MODEL
    assert [call["token_usage"]["total_tokens"] for call in receipt["provider_calls"]] == [130] * 3
    with pytest.raises(ContextBudgetExceeded):
        model.ask("test", Interpretation, "Decomposition")


@pytest.mark.parametrize(
    ("status", "updates", "category"),
    [
        (429, {}, "rate_limit"),
        (200, {"error": {"code": 429}}, "rate_limit"),
        (503, {}, "provider_failure"),
        (200, {"model": "nvidia/nemotron-3.5-super-vl"}, "invalid_response"),
        (200, {"model": "some/other:free"}, "invalid_response"),
        (200, {"usage": {"cost": 0.001}}, "invalid_response"),
        (200, {"choices": [{"finish_reason": "length"}]}, "invalid_response"),
        (200, {"choices": response_for({"kind": "question"})["choices"]}, "invalid_response"),
    ],
)
def test_provider_failure_is_recorded_without_retry(status, updates, category):
    payload = response_for(INTERPRETATION) | updates
    transport = MagicMock(return_value=(status, json.dumps(payload).encode()))
    model = OpenRouterModel(transport)
    with pytest.raises(ValueError, match="OpenRouter"):
        model.ask("test", Interpretation, "Decomposition")
    transport.assert_called_once()
    assert model.audit()["provider_calls"][0]["error_category"] == category


def test_transport_posts_only_to_openrouter_and_keeps_key_in_header(monkeypatch):
    connection = MagicMock()
    connection.getresponse.return_value = SimpleNamespace(status=429)
    factory = MagicMock(return_value=connection)
    monkeypatch.setattr("app.api.openrouter_application.HTTPSConnection", factory)
    assert exchange(b"{}", key="fixture-key") == (429, b"")
    factory.assert_called_once_with(HOST, timeout=15)
    connection.request.assert_called_once_with(
        "POST",
        "/api/v1/chat/completions",
        headers={"Content-Type": "application/json", "Authorization": "Bearer fixture-key"},
        body=b"{}",
    )
    connection.close.assert_called_once()


@pytest.mark.parametrize(
    ("primary_error", "gemini_error", "expected"),
    [
        (None, None, "groq"),
        ("GROQ_DAILY_LIMIT", None, "gemini"),
        ("GROQ_PROVIDER_COOLDOWN", "GEMINI_QUOTA", "openrouter"),
        ("GROQ_DAILY_LIMIT", "GEMINI_COOLDOWN", None),
        ("GROQ_BUSY", "GEMINI_QUOTA", None),
        ("GROQ_COOLDOWN", "GEMINI_QUOTA", None),
    ],
)
def test_openrouter_is_only_the_last_fallback(primary_error, gemini_error, expected):
    groq = MagicMock()
    gemini = MagicMock()
    openrouter = MagicMock()
    services = {"groq": groq, "gemini": gemini, "openrouter": openrouter}
    if primary_error:
        groq.submit_request.side_effect = HTTPException(429, detail=primary_error)
    if gemini_error:
        gemini.submit_request.side_effect = HTTPException(429, detail=gemini_error)
    if expected:
        assert route_new_run(groq, gemini, "question", openrouter=openrouter) is (
            services[expected].submit_request.return_value
        )
    else:
        with pytest.raises(HTTPException):
            route_new_run(groq, gemini, "question", openrouter=openrouter)
    groq.submit_request.assert_called_once()
    assert openrouter.submit_request.call_count == (expected == "openrouter")


def test_openrouter_request_cap_and_provider_cooldown():
    service = OpenRouterService(None)
    now = datetime.now(UTC)
    record = {
        "operation": "Decomposition",
        "request_number": 1,
        "status_code": 200,
        "error_category": None,
        "token_usage": {"prompt_tokens": 90, "completion_tokens": 40, "total_tokens": 130},
    }
    settled = {
        "status": "completed",
        "accounted_at": now - timedelta(minutes=2),
        "usage": {"model_calls": 1},
        "audit": {"provider": "openrouter", "model": MODEL, "provider_calls": [record]},
    }
    service.check_quota(now, [settled] * 45, None, None)
    with pytest.raises(HTTPException) as error:
        service.check_quota(now, [settled] * 46, None, None)
    assert error.value.detail == "OPENROUTER_QUOTA"
    with pytest.raises(HTTPException) as error:
        service.check_quota(now, [], now, now)
    assert error.value.headers["Retry-After"] == "3600"


def test_saved_openrouter_investigation_keeps_its_provider_without_key(monkeypatch):
    primary = MagicMock()
    connection = primary.engine.connect.return_value.__enter__.return_value
    connection.execute.return_value.scalar_one_or_none.return_value = MODEL_ID
    openrouter = MagicMock()
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setattr("app.api.application.OpenRouterService", lambda _: openrouter)
    body = SimpleNamespace(request_id=uuid4())
    assert submit_product(primary, body) is openrouter.submit_request.return_value
    assert ApplicationService(primary.engine).get(body.request_id) is openrouter.get.return_value
    primary.submit_request.assert_not_called()


def test_protected_http_route_dispatches_only_after_both_quotas_block(monkeypatch):
    monkeypatch.setenv("GEMINI_FREE_TIER_CONFIRMED", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "fixture-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key")
    monkeypatch.setenv("LOCAL_OWNER_KEY", "a" * 64)
    primary, gemini, openrouter = MagicMock(), MagicMock(), MagicMock()
    primary.submit_request.side_effect = HTTPException(429, detail="GROQ_DAILY_LIMIT")
    gemini.submit_request.side_effect = HTTPException(429, detail="GEMINI_QUOTA")
    engine = primary.engine
    connection = engine.connect.return_value.__enter__.return_value
    connection.execute.return_value.scalar_one_or_none.return_value = None
    monkeypatch.setattr("app.main.GroqService", lambda _: primary)
    monkeypatch.setattr("app.api.application.GeminiService", lambda _: gemini)
    monkeypatch.setattr("app.api.application.OpenRouterService", lambda _: openrouter)

    def submit(body):
        grant = admission.get()
        assert grant.product
        grant.run_id = body.request_id
        return RunResponse(
            run_id=body.request_id,
            input_text=body.text,
            status="running",
            document_version="fixture",
            corpus_sha256="0" * 64,
            model_id=MODEL_ID,
            started_at=datetime.now(UTC),
            completed_at=None,
            duration_ms=0,
            atomic_results=[],
            assessment_mode="hosted",
        )

    openrouter.submit_request.side_effect = submit
    with TestClient(create_app(lambda: SimpleNamespace(engine=engine))) as client:
        client.cookies.set("cv_owner", owner_session())
        response = client.post(
            "/api/v1/investigate",
            json={"text": "What must I document?"},
            headers={"Origin": "http://localhost:3000"},
        )
    assert response.status_code == 202
    assert response.json()["model_id"] == MODEL_ID
    assert "cv_run_" in response.headers["set-cookie"]
    for service in (primary, gemini, openrouter):
        service.submit_request.assert_called_once()
