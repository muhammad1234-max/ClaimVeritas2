import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api.groq_application import (
    FREE_DAILY_REQUESTS,
    FREE_DAILY_TOKENS,
    REQUESTS_RESERVED_PER_RUN,
    TOKENS_RESERVED_PER_RUN,
    GroqService,
    ProductGroqModel,
    billed_usage,
    check_admission_window,
    daily_retry_at,
    grounded_answer,
)
from app.api.owner import run_token
from app.api.product_answer import GroundedStatement, Interpretation, ProductAnswer
from app.api.progress import PRODUCT_MARKER, authorize, cookie_name
from app.core.config import Settings
from app.core.groq_fake_https import FakeHTTPSReply
from app.core.groq_tokens import VOCAB_SHA256
from app.main import create_app
from app.workflow.graph import run_workflow
from app.workflow.groq_optimized import optimized_limits
from app.workflow.nodes import Nodes
from app.workflow.schemas import ClaimResult
from tests.workflow_support import TEXT, SyntheticTools, assessment

pytestmark = pytest.mark.allow_hosts(["127.0.0.1", "::1"])


def quota_run(at, tokens=1500):
    return {
        "accounted_at": at,
        "status": "completed",
        "usage": {"model_calls": 1},
        "audit": {
            "execution_mode": "hosted_https",
            "candidate_model": "openai/gpt-oss-120b",
            "reasoning_effort": "low",
            "max_requests": 3,
            "context_policy": "lossless_contained_windows_v2",
            "provider_calls": [
                {
                    "operation": "Decomposition",
                    "provider": "groq",
                    "model": "openai/gpt-oss-120b",
                    "execution_mode": "hosted",
                    "request_number": 1,
                    "input_reserved": 3000,
                    "output_limit": 1024,
                    "status_code": 200,
                    "error_category": None,
                    "latency_ms": 250.0,
                    "token_usage": {
                        "prompt_tokens": tokens - 100,
                        "completion_tokens": 100,
                        "total_tokens": tokens,
                    },
                }
            ],
        },
    }


def test_small_settled_runs_release_quota_beyond_old_cap():
    at = datetime.now(UTC) - timedelta(hours=5)
    settled = quota_run(at)
    assert billed_usage(settled) == (1500, 1)
    assert daily_retry_at([settled] * 30) is None
    for uncertain in (
        {**settled, "status": "failed"},
        {**settled, "status": "running"},
        {**settled, "audit": None},
        {**settled, "usage": {"model_calls": 3}},
    ):
        assert billed_usage(uncertain) == (TOKENS_RESERVED_PER_RUN, REQUESTS_RESERVED_PER_RUN)
    assert daily_retry_at([{**settled, "status": "failed"}] * 14) == at + timedelta(days=1)


def test_budget_uses_admission_accounting_for_settled_and_uncertain_runs(monkeypatch):
    service = GroqService(None)
    now = datetime.now(UTC)
    settled = quota_run(now)
    monkeypatch.setattr(
        service,
        "recent_usage",
        lambda conn, at: [
            settled,
            {**settled, "status": "running"},
            {**settled, "status": "failed"},
        ],
    )
    assert service.budget(None, now) == {
        "provider": "groq",
        "tokens_accounted": 1500 + 2 * TOKENS_RESERVED_PER_RUN,
        "token_limit": FREE_DAILY_TOKENS,
        "requests_accounted": 1 + 2 * REQUESTS_RESERVED_PER_RUN,
        "request_limit": FREE_DAILY_REQUESTS,
    }


def test_hosted_owner_unlock_requires_configured_origin_and_secure_cookie(monkeypatch):
    monkeypatch.setenv("HOSTED_WORKSPACE_ORIGIN", "https://claimveritas-demo.vercel.app")
    monkeypatch.setenv("LOCAL_OWNER_KEY", "a" * 64)
    with TestClient(create_app()) as client:
        target = "/api/v1/owner/session"
        body = {"access_key": "a" * 64}
        assert client.post(target, json=body).status_code == 403
        assert (
            client.post(
                target, json=body, headers={"Origin": "https://another.vercel.app"}
            ).status_code
            == 403
        )
        response = client.post(
            target, json=body, headers={"Origin": "https://claimveritas-demo.vercel.app"}
        )
        assert response.status_code == 204
        assert "Secure" in response.headers["set-cookie"]
        assert "HttpOnly" in response.headers["set-cookie"]


def test_only_local_owner_can_read_provider_budgets(monkeypatch):
    from app.api.owner import owner_session

    monkeypatch.setenv("APP_INFERENCE_MODE", "groq")
    monkeypatch.setenv("LOCAL_OWNER_KEY", "a" * 64)
    engine = MagicMock()
    primary = MagicMock()
    snapshot = {
        "provider": "groq",
        "tokens_accounted": 1500,
        "token_limit": FREE_DAILY_TOKENS,
        "requests_accounted": 1,
        "request_limit": FREE_DAILY_REQUESTS,
    }
    primary.budget.return_value = snapshot
    monkeypatch.setattr("app.main.GroqService", lambda _: primary)
    monkeypatch.setattr("app.main.configured_fallbacks", lambda *_: (None, None))
    with TestClient(create_app(lambda: SimpleNamespace(engine=engine))) as client:
        assert client.get("/api/v1/investigate").json() == {"available": True, "authorized": False}
        primary.budget.assert_not_called()
        client.cookies.set("cv_owner", owner_session())
        response = client.get("/api/v1/investigate")
        assert response.headers["cache-control"] == "no-store"
        assert response.json() == {"available": True, "authorized": True, "budgets": [snapshot]}
    primary.submit_request.assert_not_called()


def test_public_hosted_investigations_admit_visitors_and_keep_budgets_private(monkeypatch):
    origin = "https://claimveritas-demo.vercel.app"
    monkeypatch.setenv("APP_INFERENCE_MODE", "groq")
    monkeypatch.setenv("HOSTED_WORKSPACE_ORIGIN", origin)
    monkeypatch.setenv("HOSTED_PUBLIC_INVESTIGATIONS", "true")
    monkeypatch.setenv("LOCAL_OWNER_KEY", "a" * 64)
    engine = MagicMock()
    primary = MagicMock()
    monkeypatch.setattr("app.main.GroqService", lambda _: primary)
    submit = MagicMock(side_effect=HTTPException(429, detail="GROQ_DAILY_LIMIT"))
    monkeypatch.setattr("app.main.submit_product", submit)
    with TestClient(create_app(lambda: SimpleNamespace(engine=engine))) as client:
        assert client.get("/api/v1/investigate", headers={"Origin": origin}).json() == {
            "available": True,
            "authorized": True,
        }
        assert client.get("/api/v1/investigate").json()["authorized"] is False
        primary.budget.assert_not_called()
        for other_origin in ("https://other.vercel.app", "http://localhost:3000"):
            assert (
                client.post(
                    "/api/v1/investigate", json={"text": "Test?"}, headers={"Origin": other_origin}
                ).status_code
                == 403
            )
        submit.assert_not_called()
        assert (
            client.post(
                "/api/v1/investigate", json={"text": "Test?"}, headers={"Origin": origin}
            ).status_code
            == 429
        )
    submit.assert_called_once()


def test_daily_budget_waits_until_enough_tokens_and_requests_expire():
    oldest = datetime.now(UTC) - timedelta(hours=5)
    newer = oldest + timedelta(hours=2)
    assert daily_retry_at([quota_run(oldest), *[quota_run(newer)] * 126]) == newer + timedelta(
        days=1
    )
    small = quota_run(newer, tokens=100)
    assert daily_retry_at([small] * (FREE_DAILY_REQUESTS - REQUESTS_RESERVED_PER_RUN)) is None
    assert daily_retry_at([small] * FREE_DAILY_REQUESTS) == newer + timedelta(days=1)


def test_admission_reports_the_blocking_window_and_exact_retry_delay():
    now = datetime.now(UTC)
    with pytest.raises(HTTPException) as error:
        check_admission_window(now, now + timedelta(hours=1), now, None)
    assert error.value.detail == "GROQ_DAILY_LIMIT"
    assert error.value.headers == {"Retry-After": "3600"}
    with pytest.raises(HTTPException) as error:
        check_admission_window(now, None, now, None)
    assert error.value.detail == "GROQ_COOLDOWN"
    assert error.value.headers == {"Retry-After": "65"}
    with pytest.raises(HTTPException) as error:
        check_admission_window(now, None, now, now)
    assert error.value.detail == "GROQ_PROVIDER_COOLDOWN"
    check_admission_window(now, now, None, None)


def product_model(responses):
    calls = []

    def exchange(raw):
        body = json.loads(raw)
        contract = body["response_format"]["json_schema"]
        calls.append(contract["name"])
        if contract["name"] == "PassageSelection":
            assert contract["strict"] is True
            assert contract["schema"]["properties"] == {
                "first_passage_id": {"type": "integer"},
                "second_passage_id": {"type": "integer"},
            }
        content = responses[len(calls) - 1]
        reply = {
            "object": "chat.completion",
            "model": "openai/gpt-oss-120b",
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(content),
                    },
                }
            ],
        }
        return FakeHTTPSReply(200, json.dumps(reply).encode())

    model = ProductGroqModel(
        exchange,
        sections={},
        counter=SimpleNamespace(
            measure=lambda _: {
                "estimated_input_tokens": 700,
                "serialized_ordinary_tokens": 188,
                "wire_bytes": 1000,
                "byte_framing_allocation_units": 1512,
                "framing_allowance": 512,
                "tokenizer_sha256": VOCAB_SHA256,
            }
        ),
        settings=Settings(_env_file=None, llm_provider="groq", llm_model="openai/gpt-oss-120b"),
    )
    return model, calls


@pytest.mark.parametrize(
    ("kind", "conclusion", "expected", "large_retrieval"),
    [
        ("question", "supports", "SUPPORTED", False),
        ("question", "supports", "SUPPORTED", True),
        ("claim", "contradicts", "CONTRADICTED", False),
        ("situational", "supports", "SUPPORTED", False),
    ],
)
def test_product_uses_real_graph_and_keeps_original_input(
    kind, conclusion, expected, large_retrieval, monkeypatch
):
    original = "  Given this system, do I need a documented assessment? ⚖  "
    model, calls = product_model(
        [
            {
                "kind": kind,
                "target": "A documented assessment is required",
                "query": "assessment duty",
            },
            {"first_passage_id": 1, "second_passage_id": 0},
            {
                **assessment(conclusion),
                "direct": {"text": "A documented assessment is required.", "evidence_ids": ["e1"]},
                "conditions": None,
            },
        ]
    )
    tools = SyntheticTools()
    if large_retrieval:
        original_windows = Nodes.windows

        def full_retrieval_windows(hits):
            return original_windows(hits) + [
                {"section_id": f"fixture:ANNEX_{index}", "start": 0, "text": TEXT * 60}
                for index in range(14)
            ]

        monkeypatch.setattr(Nodes, "windows", staticmethod(full_retrieval_windows))
    output = run_workflow(original, model, tools, limits=GroqService(None).limits)
    assert output["status"] == "completed"
    assert output["input_text"] == original
    result = ClaimResult.model_validate_json(json.dumps(output["atomic_results"][0]))
    assert result.claim.text == original
    assert result.machine_verdict == expected
    assert result.evidence[0].citation.quote == TEXT
    assert tools.searches == ["assessment duty"]
    assert calls == ["Interpretation", "PassageSelection", "GroundedAssessment"]
    answer = grounded_answer(output, result)
    assert answer.direct.evidence_ids == ["e1"]
    if kind == "situational":
        assert "Applicability depends" in answer.unresolved
    answer.direct.evidence_ids = ["e2"]
    with pytest.raises(ValueError, match="Unknown evidence"):
        answer.validate_grounding({"e1": "supports"}, expected)


@pytest.mark.parametrize("kind", ["ambiguous", "compound", "outside_corpus"])
def test_unresolved_input_abstains_without_retrieval_or_synthesis(kind):
    model, calls = product_model([{"kind": kind, "target": "", "query": ""}])
    tools = SyntheticTools()
    output = run_workflow("An unresolved question?", model, tools, limits=optimized_limits())
    assert output["status"] == "completed"
    result = ClaimResult.model_validate_json(json.dumps(output["atomic_results"][0]))
    assert result.machine_verdict == "INSUFFICIENT_EVIDENCE"
    assert not tools.searches and calls == ["Interpretation"]
    assert grounded_answer(output, result).direct is None


def test_owner_authorization_and_durable_run_marker(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCAL_OWNER_KEY", "a" * 64)
    monkeypatch.setenv("LOCAL_PROGRESS_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("APP_INFERENCE_MODE", "mock")
    headers = {"Origin": "http://localhost:3000"}
    with TestClient(create_app()) as client:
        assert (
            client.post("/api/v1/investigate", headers=headers, json={"text": "Test?"}).status_code
            == 403
        )
        assert (
            client.post(
                "/api/v1/owner/session", headers=headers, json={"access_key": "b" * 64}
            ).status_code
            == 403
        )
        response = client.post(
            "/api/v1/owner/session", headers=headers, json={"access_key": "a" * 64}
        )
        assert response.status_code == 204 and "HttpOnly" in response.headers["set-cookie"]
        assert client.get("/api/v1/investigate").json() == {"available": False, "authorized": True}
    run_id = uuid4()
    engine = MagicMock()
    connection = engine.connect.return_value.__enter__.return_value
    connection.execute.return_value.scalar_one_or_none.return_value = PRODUCT_MARKER
    with pytest.raises(HTTPException, match="403"):
        authorize(SimpleNamespace(cookies={}), run_id, engine=engine, stream=True)
    authorize(
        SimpleNamespace(cookies={cookie_name(run_id): run_token(run_id)}),
        run_id,
        engine=engine,
        stream=True,
    )


def test_groq_readiness_fails_closed_without_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(HTTPException, match="503"):
        GroqService(None).ready()


def test_article_12_answer_preserves_verified_capability_wording():
    quote = (
        "High-risk AI systems shall technically allow for the automatic recording "
        "of events (logs) over the lifetime of the system."
    )
    answer = ProductAnswer(
        interpretation=Interpretation(kind="question", target="Logging", query="logging"),
        direct=GroundedStatement(
            text="The system must automatically record events.", evidence_ids=["e1", "e2"]
        ),
        unresolved="",
        clarification="",
    )
    matches = [("e1", "document:ART_12_P1", quote)]
    corrected = answer.preserve_logging_requirement(matches)
    assert corrected.direct.text == quote and corrected.direct.evidence_ids == ["e1"]
    assert "technical capability" in corrected.unresolved
    assert corrected.preserve_logging_requirement(matches) == corrected
    assert answer.preserve_logging_requirement([("e1", "document:ART_12", "Other text")]) == answer
    assert answer.preserve_logging_requirement([("e3", "document:ART_12", quote)]) == answer
