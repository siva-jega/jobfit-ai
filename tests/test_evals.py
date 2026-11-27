import json
from pathlib import Path

from jobfit.evals import DATASETS, SPLITS, evaluate_extraction, evaluate_ranking, load_extraction
from jobfit.extract import DictionaryExtractor, LexicalExtractor
from jobfit.taxonomy import load_taxonomy


def test_gold_labels_use_taxonomy_names():
    tax = load_taxonomy()
    for filename in SPLITS.values():
        for doc in load_extraction(DATASETS / filename):
            assert all(g in tax for g in doc["gold"]), doc["id"]


def test_splits_do_not_overlap():
    texts = [{d["text"] for d in load_extraction(DATASETS / f)} for f in SPLITS.values()]
    assert not (texts[0] & texts[1])


def test_lexical_beats_baseline_on_holdout():
    docs = load_extraction(DATASETS / SPLITS["holdout"])
    base = evaluate_extraction(DictionaryExtractor(), docs)
    lex = evaluate_extraction(LexicalExtractor(), docs)
    assert lex.f1 > base.f1
    assert lex.false_positives_on_negatives <= base.false_positives_on_negatives


def test_ranking_report_is_bounded():
    r = evaluate_ranking("skills")
    assert 0 <= r.ndcg_at_3 <= 1 and 0 <= r.mrr <= 1


def test_matching_labels_reference_known_ids():
    data = json.loads(Path(DATASETS / "matching_v1.json").read_text())
    for job, labels in data["relevance"].items():
        assert job in data["jobs"]
        assert set(labels) <= set(data["resumes"])
