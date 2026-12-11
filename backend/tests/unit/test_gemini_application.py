import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api.application import route_new_run, submit_product
from app.api.gemini_application import (
    HOST,
    MODEL,
    MODEL_ID,
    GeminiModel,
    GeminiService,
    enabled,
    exchange,
)
from app.api.groq_application import grounded_answer
from app.api.owner import owner_session
from app.api.product_answer import Interpretation
from app.api.progress import admission
from app.api.schemas import RunResponse
from app.core.config import Settings
from app.main import create_app
from app.workflow.graph import run_workflow
from app.workflow.groq_optimized import optimized_limits
from app.workflow.schemas import ClaimResult
from tests.workflow_support import TEXT, SyntheticTools, assessment

pytestmark = pytest.mark.allow_hosts(["127.0.0.1", "::1"])


def envelope(content):
    return {
        "modelVersion": MODEL,
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 30,
            "thoughtsTokenCount": 5,
            "totalTokenCount": 135,
        },
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": json.dumps(content)},
                    ],
                },
            }
        ],
    }


def test_gemini_uses_same_workflow_and_preserves_source_grounding(monkeypatch):
    dispatch_times = []
    elapsed = 0

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds

    clock = SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep)
    monkeypatch.setattr("app.api.groq_application.time", clock)
    monkeypatch.setattr("app.api.structured_fallback.time", clock)
    payloads = iter(
        [
            {"kind": "question", "target": "Document an assessment", "query": "assessment duty"},
            {"first_passage_id": 1, "second_passage_id": 0},
            {**assessment(), "direct": {"text": TEXT, "evidence_ids": ["e1"]}, "conditions": None},
        ]
    )

    def simulated(body):
        request = json.loads(body)
        assert set(request) == {"contents", "generationConfig"}
        assert request["generationConfig"]["responseMimeType"] == "application/json"
        assert request["generationConfig"]["responseJsonSchema"]["type"] == "object"
        dispatch_times.append(elapsed)
        return 200, json.dumps(envelope(next(payloads))).encode()

    output = run_workflow(
        "Do I need a documented assessment?",
        GeminiModel(simulated),
        SyntheticTools(),
        limits=optimized_limits(),
    )
    result = ClaimResult.model_validate_json(json.dumps(output["atomic_results"][0]))
    assert result.machine_verdict == "SUPPORTED"
    assert result.evidence[0].citation.quote == TEXT
    assert grounded_answer(output, result).direct.evidence_ids == ["e1"]
    assert dispatch_times == [0, 21, 42]
    receipt = GeminiService(None).validate_provider_audit(output["provider_audit"])
    assert receipt["provider"] == "gemini" and receipt["model"] == MODEL
    assert [call["token_usage"]["total_tokens"] for call in receipt["provider_calls"]] == [135] * 3


@pytest.mark.parametrize(
    ("status", "response", "error"),
    [
        (429, b"", "rate_limit"),
        (500, b"", "provider_failure"),
        (200, b"not-json", "invalid_response"),
        (200, json.dumps(envelope({"kind": "question"})).encode(), "invalid_response"),
    ],
)
def test_gemini_rejects_http_and_schema_failures_without_retry(status, response, error):
    transport = MagicMock(return_value=(status, response))
    model = GeminiModel(transport)
    with pytest.raises(ValueError, match="Gemini"):
        model.ask("test", Interpretation, "Decomposition")
    transport.assert_called_once()
    assert model.audit()["provider_calls"][0]["error_category"] == error


def test_native_transport_keeps_key_in_header_and_only_contacts_google(monkeypatch):
    connection = MagicMock()
    connection.getresponse.return_value = SimpleNamespace(status=429)
    factory = MagicMock(return_value=connection)
    monkeypatch.setattr("app.api.gemini_application.HTTPSConnection", factory)
    assert exchange(b"{}", key="test-fixture-key") == (429, b"")
    factory.assert_called_once_with(HOST, timeout=15)
    connection.request.assert_called_once_with(
        "POST",
        f"/v1beta/models/{MODEL}:generateContent",
        body=b"{}",
        headers={"Content-Type": "application/json", "x-goog-api-key": "test-fixture-key"},
    )
    connection.close.assert_called_once()


@pytest.mark.parametrize("reason", ["GROQ_DAILY_LIMIT", "GROQ_PROVIDER_COOLDOWN"])
def test_routes_to_gemini_after_groq_pre_dispatch_quota_block(reason):
    groq = MagicMock()
    groq.submit_request.side_effect = HTTPException(429, detail=reason)
    gemini = MagicMock()
    assert route_new_run(groq, gemini, "question") is gemini.submit_request.return_value
    gemini.submit_request.assert_called_once_with("question")


@pytest.mark.parametrize("reason", [None, "GROQ_COOLDOWN", "GROQ_BUSY", "OTHER_FAILURE"])
def test_routing_keeps_primary_for_admission_success_or_nonquota_errors(reason):
    primary, fallback = MagicMock(), MagicMock()
    if reason:
        primary.submit_request.side_effect = HTTPException(429, detail=reason)
        with pytest.raises(HTTPException):
            route_new_run(primary, fallback, "question")
    else:
        assert route_new_run(primary, fallback, "question") is primary.submit_request.return_value
    fallback.submit_request.assert_not_called()


def test_gemini_free_tier_opt_in_and_independent_budget():
    assert not enabled(Settings(_env_file=None, gemini_api_key="fixture-key"))
    assert enabled(
        Settings(_env_file=None, gemini_api_key="fixture-key", gemini_free_tier_confirmed=True)
    )
    service = GeminiService(None)
    assert service.model_id == MODEL_ID
    now = datetime.now(UTC)
    held = {"status": "running", "accounted_at": now, "audit": None}
    with pytest.raises(HTTPException) as error:
        service.check_quota(now, [held] * 5, None, None)
    assert error.value.detail == "GEMINI_QUOTA"
    assert error.value.headers["Retry-After"] == "86400"


def test_gemini_paces_consecutive_runs_and_backs_off_after_a_provider_limit():
    service = GeminiService(None)
    now = datetime.now(UTC)
    with pytest.raises(HTTPException) as error:
        service.check_quota(now, [], now, None)
    assert error.value.headers["Retry-After"] == "21"
    service.check_quota(now, [], now - timedelta(seconds=21), None)
    with pytest.raises(HTTPException) as error:
        service.check_quota(now, [], now, now)
    assert error.value.headers["Retry-After"] == "3600"


def test_existing_gemini_run_keeps_provider_on_resubmission(monkeypatch):
    primary = MagicMock()
    connection = primary.engine.connect.return_value.__enter__.return_value
    connection.execute.return_value.scalar_one_or_none.return_value = MODEL_ID
    fallback = MagicMock()
    monkeypatch.setattr("app.api.application.GeminiService", lambda _: fallback)
    body = SimpleNamespace(request_id=uuid4())
    assert submit_product(primary, body) is fallback.submit_request.return_value
    primary.submit_request.assert_not_called()


def test_protected_http_submission_keeps_gemini_identity(monkeypatch):
    monkeypatch.setenv("GEMINI_FREE_TIER_CONFIRMED", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "fixture-key")
    monkeypatch.setenv("LOCAL_OWNER_KEY", "a" * 64)
    primary = MagicMock()
    primary.submit_request.side_effect = HTTPException(429, detail="GROQ_DAILY_LIMIT")
    monkeypatch.setattr("app.main.GroqService", lambda _: primary)
    engine = primary.engine.connect.return_value.__enter__.return_value
    engine.execute.return_value.scalar_one_or_none.return_value = None
    fallback = MagicMock()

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

    fallback.submit_request.side_effect = submit
    monkeypatch.setattr("app.api.application.GeminiService", lambda _: fallback)
    with TestClient(create_app(lambda: SimpleNamespace(engine=primary.engine))) as client:
        client.cookies.set("cv_owner", owner_session())
        response = client.post(
            "/api/v1/investigate",
            json={"text": "What must I document?"},
            headers={"Origin": "http://localhost:3000"},
        )
    assert response.status_code == 202
    assert response.json()["model_id"] == MODEL_ID
    assert "cv_run_" in response.headers["set-cookie"]
    primary.submit_request.assert_called_once()
    fallback.submit_request.assert_called_once()
