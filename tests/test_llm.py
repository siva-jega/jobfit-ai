import json
from types import SimpleNamespace

import pytest

from jobfit.extract import ExtractionError, LLMExtractor


class FakeClient:
    """Mimics openai.OpenAI().chat.completions.create and records the request."""

    def __init__(self, content: str):
        self.content = content
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])


TEXT = "Built a RAG service with LangGraph and Postgres, plus a bit of Elixir."


def _extractor(skills):
    return LLMExtractor(client=FakeClient(json.dumps({"skills": skills})), model="test-model")


def test_grounded_skills_are_mapped_to_taxonomy():
    result = _extractor(
        [
            {"name": "Retrieval-Augmented Generation", "evidence": "RAG"},
            {"name": "LangGraph", "evidence": "LangGraph"},
            {"name": "PostgreSQL", "evidence": "Postgres"},
        ]
    ).extract(TEXT)
    assert result.names() == {"Retrieval-Augmented Generation", "LangGraph", "PostgreSQL"}
    assert result.dropped == []


def test_hallucinated_evidence_is_dropped():
    result = _extractor(
        [{"name": "Kubernetes", "evidence": "deployed on Kubernetes"}, {"name": "LangGraph", "evidence": "LangGraph"}]
    ).extract(TEXT)
    assert result.names() == {"LangGraph"}
    assert result.dropped == ["Kubernetes"]


def test_unknown_skills_are_kept_as_unmapped():
    result = _extractor([{"name": "Elixir", "evidence": "Elixir"}]).extract(TEXT)
    assert result.names() == set()
    assert result.unmapped == ["Elixir"]


def test_request_uses_strict_json_schema_and_temperature_zero():
    ext = _extractor([])
    ext.extract(TEXT)
    req = ext.client.requests[0]
    assert req["temperature"] == 0
    assert req["response_format"]["type"] == "json_schema"
    assert req["response_format"]["json_schema"]["strict"] is True


def test_malformed_output_raises():
    ext = LLMExtractor(client=FakeClient("not json"), model="test-model")
    with pytest.raises(ExtractionError):
        ext.extract(TEXT)
