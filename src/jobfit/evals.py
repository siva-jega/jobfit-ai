"""Evaluation harness.

Extraction: micro precision / recall / F1 against hand-labeled gold skills,
false positives on negative documents, mean latency, and (LLM only) the share
of returned skills dropped because their evidence was not in the text.

Matching: rank every resume for every job and compare against graded relevance
labels with NDCG@3 and MRR (rank of the first strong fit).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from jobfit.embeddings import Similarity, TfidfSimilarity
from jobfit.extract import Extractor, LexicalExtractor, get_extractor
from jobfit.match import match

DATASETS = Path(__file__).resolve().parents[2] / "evals" / "datasets"


@dataclass
class ExtractionReport:
    extractor: str
    docs: int
    precision: float
    recall: float
    f1: float
    false_positives_on_negatives: int
    mean_latency_ms: float
    hallucination_rate: float | None
    errors: list[dict]


@dataclass
class RankingReport:
    method: str
    ndcg_at_3: float
    mrr: float


def load_extraction(path: Path | None = None) -> list[dict]:
    path = path or DATASETS / "extraction_v1.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evaluate_extraction(extractor: Extractor, docs: list[dict] | None = None) -> ExtractionReport:
    docs = docs or load_extraction()
    tp = fp = fn = neg_fp = 0
    returned = dropped = 0
    latencies, errors = [], []
    for doc in docs:
        start = time.perf_counter()
        result = extractor.extract(doc["text"])
        latencies.append((time.perf_counter() - start) * 1000)
        pred, gold = result.names(), set(doc["gold"])
        returned += len(result.skills) + len(result.dropped) + len(result.unmapped)
        dropped += len(result.dropped)
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
        if not gold:
            neg_fp += len(pred)
        if pred != gold:
            errors.append({"id": doc["id"], "false_pos": sorted(pred - gold), "false_neg": sorted(gold - pred)})
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return ExtractionReport(
        extractor=extractor.name,
        docs=len(docs),
        precision=round(precision, 3),
        recall=round(recall, 3),
        f1=round(f1, 3),
        false_positives_on_negatives=neg_fp,
        mean_latency_ms=round(sum(latencies) / len(latencies), 2),
        hallucination_rate=round(dropped / returned, 3) if extractor.name == "llm" and returned else None,
        errors=errors,
    )


def _dcg(gains: list[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def evaluate_ranking(
    method: str = "skills",
    extractor: Extractor | None = None,
    similarity: Similarity | None = None,
    path: Path | None = None,
    k: int = 3,
) -> RankingReport:
    """method: 'text' ranks by document similarity only (naive keyword/ATS style); 'skills' uses the full matcher."""
    data = json.loads((path or DATASETS / "matching_v1.json").read_text())
    extractor = extractor or LexicalExtractor()
    similarity = similarity or TfidfSimilarity()
    ndcgs, rrs = [], []
    for job_id, job_text in data["jobs"].items():
        labels = data["relevance"].get(job_id, {})
        scored = []
        for rid, resume in data["resumes"].items():
            if method == "text":
                s = similarity.score(resume, job_text)
            else:
                s = match(resume, job_text, extractor=extractor, similarity=similarity).score
            scored.append((s, rid))
        ranking = [rid for _, rid in sorted(scored, key=lambda x: (-x[0], x[1]))]
        gains = [labels.get(rid, 0) for rid in ranking]
        ideal = sorted(labels.values(), reverse=True)
        ndcgs.append(_dcg(gains[:k]) / _dcg(ideal[:k]) if ideal else 0.0)
        first = next((i for i, g in enumerate(gains) if g == max(ideal, default=0)), None)
        rrs.append(1 / (first + 1) if first is not None else 0.0)
    return RankingReport(method=method, ndcg_at_3=round(sum(ndcgs) / len(ndcgs), 3), mrr=round(sum(rrs) / len(rrs), 3))


SPLITS = {
    # Written alongside the taxonomy; aliases were tuned against it, so scores are optimistic.
    "dev": "extraction_v1.jsonl",
    # Written after the taxonomy was frozen and never used for tuning: the honest number.
    "holdout": "extraction_holdout_v1.jsonl",
}


def run(extractors: list[str], out_dir: Path | None = None) -> dict:
    extraction: dict[str, list[ExtractionReport]] = {}
    for split, filename in SPLITS.items():
        docs = load_extraction(DATASETS / filename)
        extraction[split] = [evaluate_extraction(get_extractor(name), docs) for name in extractors]
    ranking = [evaluate_ranking("text"), evaluate_ranking("skills")]
    report = {
        "extraction": {split: [asdict(r) for r in reports] for split, reports in extraction.items()},
        "ranking": [asdict(r) for r in ranking],
    }
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "latest.json").write_text(json.dumps(report, indent=2))
        (out_dir / "latest.md").write_text(to_markdown(extraction, ranking))
    return report


def to_markdown(extraction: dict[str, list[ExtractionReport]], ranking: list[RankingReport]) -> str:
    lines = [
        "## Skill extraction",
        "",
        "`dev` was written alongside the taxonomy (optimistic). `holdout` was written after the taxonomy was",
        "frozen and is never used for tuning.",
        "",
        "| Split | Docs | Extractor | Precision | Recall | F1 | False positives on negative docs "
        "| Mean latency (ms) | Hallucination rate |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for split, reports in extraction.items():
        for r in reports:
            hall = "n/a" if r.hallucination_rate is None else f"{r.hallucination_rate:.1%}"
            lines.append(
                f"| {split} | {r.docs} | {r.extractor} | {r.precision:.3f} | {r.recall:.3f} | {r.f1:.3f} | "
                f"{r.false_positives_on_negatives} | {r.mean_latency_ms} | {hall} |"
            )
    lines += [
        "",
        "## Resume ranking (4 jobs x 8 resumes, graded relevance)",
        "",
        "| Method | NDCG@3 | MRR |",
        "|---|---|---|",
    ]
    names = {"text": "Text similarity only (keyword-ATS style)", "skills": "JobFit skill matcher"}
    for r in ranking:
        lines.append(f"| {names.get(r.method, r.method)} | {r.ndcg_at_3:.3f} | {r.mrr:.3f} |")
    return "\n".join(lines) + "\n"
