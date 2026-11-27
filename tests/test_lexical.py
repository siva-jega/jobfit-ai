import pytest

from jobfit.extract import DictionaryExtractor, LexicalExtractor


@pytest.fixture(scope="module")
def lex():
    return LexicalExtractor()


def test_aliases_and_abbreviations(lex):
    names = lex.extract("Shipped RAG on k8s with Postgres, sklearn and LLMs.").names()
    expected = {"Retrieval-Augmented Generation", "Kubernetes", "PostgreSQL", "scikit-learn", "Large Language Models"}
    assert expected <= names


@pytest.mark.parametrize(
    "text",
    [
        "We go to market quickly.",
        "The team will react fast to feedback.",
        "She leads from the helm.",
        "Please rest and recharge.",
    ],
)
def test_ambiguous_words_are_not_skills(lex, text):
    assert lex.extract(text).names() == set()


def test_case_sensitive_terms_still_match(lex):
    assert {"Go", "React", "Helm"} <= lex.extract("Services in Go, UI in React, deploys with Helm.").names()


def test_typos_are_fuzzy_matched(lex):
    assert {"Kubernetes", "PostgreSQL"} <= lex.extract("Kubernets and Postgress experience").names()


def test_implied_parents(lex):
    result = lex.extract("Serverless with AWS Lambda and pgvector.")
    names = result.names()
    assert {"AWS Lambda", "AWS", "pgvector", "PostgreSQL"} <= names
    assert next(s for s in result.skills if s.name == "PostgreSQL").implied  # only pgvector is written


def test_evidence_is_a_span_of_the_input(lex):
    text = "Fine-tuned models with QLoRA and tracked them in Weights & Biases."
    for skill in lex.extract(text).skills:
        assert skill.evidence in text


def test_baseline_misses_aliases_that_lexical_catches(lex):
    text = "Agentic workflows with tool calling on k8s."
    assert DictionaryExtractor().extract(text).names() == set()
    assert {"AI Agents", "Function Calling", "Kubernetes"} <= lex.extract(text).names()
