import json
from types import SimpleNamespace

import pytest

from app.api.groq_application import DemoGroqModel, PassageSelection, SingleClaimCheck
from app.core.config import Settings
from app.workflow.schemas import Decomposition


@pytest.mark.parametrize("is_single", [True, False])
def test_groq_demo_maps_single_claim_without_model_offsets(is_single, monkeypatch):
    claim = "  The system records events. ⚖  "
    records = []
    waits = []
    monkeypatch.setattr("app.api.groq_application.time.monotonic", lambda: 10.0)
    monkeypatch.setattr("app.api.groq_application.time.sleep", waits.append)

    def complete(*, prompt, response_schema):
        assert waits == [65.0]
        assert response_schema is SingleClaimCheck
        assert json.loads(prompt.rpartition("\n")[2]) == {"input": claim}
        records.append({})
        return SingleClaimCheck(single_claim=is_single)

    model = DemoGroqModel(
        lambda _: None,
        sections={},
        counter=SimpleNamespace(measure=lambda _: {"estimated_input_tokens": 600}),
        settings=Settings(_env_file=None, llm_provider="groq", llm_model="openai/gpt-oss-120b"),
    )
    model.next_request = 75.0
    model.client = SimpleNamespace(complete=complete, records=records)
    result = model.complete(
        prompt="Decompose.\n" + json.dumps({"input": claim}), response_schema=Decomposition
    )

    assert result.ambiguous is not is_single
    assert result.claims[0].model_dump() == {"text": claim, "start": 0, "end": len(claim)}
    assert records == [{"operation": "Decomposition"}]
    assert model.measurements == [{"estimated_input_tokens": 600, "operation": "Decomposition"}]


@pytest.mark.parametrize(("ids", "expected_count"), [((1, 0), 1), ((1, 1), 1), ((0, 0), 0)])
def test_groq_passage_id_resolves_to_original_window_offsets(monkeypatch, ids, expected_count):
    passage = "The system shall record events before initial deployment."
    window = {"section_id": "source:ART_1", "start": 80, "text": "  " + passage + "  "}

    def ask(_model, question, schema, operation):
        assert schema is PassageSelection and operation == "Selection"
        assert json.loads(question.rpartition("\n")[2])["passages"] == [[1, "ART_1", passage]]
        return PassageSelection(first_passage_id=ids[0], second_passage_id=ids[1])

    monkeypatch.setattr(DemoGroqModel, "ask", ask)
    model = DemoGroqModel(
        lambda _: None,
        sections={},
        counter=None,
        settings=Settings(_env_file=None, llm_provider="groq", llm_model="openai/gpt-oss-120b"),
    )
    selected = model.select_passages({"claim": passage, "windows": [window]})
    assert len(selected.spans) == expected_count
    if not expected_count:
        return
    assert selected.spans[0].model_dump() == {
        "section_id": "source:ART_1",
        "start": 82,
        "end": 82 + len(passage),
    }
