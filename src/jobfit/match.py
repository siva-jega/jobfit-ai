"""Resume-to-job matching with an explainable score.

1. Split the job description into must-have and nice-to-have sections.
2. Extract skills from both documents with the same extractor.
3. Credit each job skill: 1.0 for an exact match, 0.5 for a substitutable skill
   (Milvus for Pinecone, GCP for AWS), 0 otherwise. Must-haves weigh 2x.
4. Blend with whole-document similarity (15%) so wording still counts a little.

The result lists matched, substituted and missing skills so a person can see
why a resume scored the way it did instead of trusting a single number.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from jobfit.embeddings import Similarity, get_similarity
from jobfit.extract import Extractor, LexicalExtractor
from jobfit.taxonomy import Taxonomy, load_taxonomy

MUST_WEIGHT = 2.0
NICE_WEIGHT = 1.0
SUBSTITUTE_CREDIT = 0.5
SKILL_SHARE = 0.85

_HEADER = re.compile(
    r"(?im)(?P<h>must[- ]haves?|requirements|required|qualifications|what you.ll need|"
    r"nice[- ]to[- ]haves?|preferred(?: qualifications)?|bonus(?: points)?|good to have)\s*:"
)
_NICE_HEADER = re.compile(r"(?i)^(nice|preferred|bonus|good to have)")
_NICE_INLINE = re.compile(r"(?i)\b(a plus|is a plus|are a plus|preferred|nice to have|bonus)\b")


class Substitution(BaseModel):
    required: str
    has: str


class MatchResult(BaseModel):
    score: float = Field(description="0-100 overall fit")
    skill_score: float = Field(description="0-1 weighted skill coverage")
    text_similarity: float = Field(description="0-1 whole-document similarity")
    similarity_backend: str
    matched: list[str]
    substituted: list[Substitution]
    missing_must: list[str]
    missing_nice: list[str]
    resume_skills: list[str]
    job_must: list[str]
    job_nice: list[str]


def requirement_segments(job_text: str) -> list[tuple[str, bool]]:
    """Return (segment, is_must) pairs. Text before any header counts as must-have."""
    segments: list[tuple[str, bool]] = []
    pos, must = 0, True
    for m in _HEADER.finditer(job_text):
        segments.append((job_text[pos : m.start()], must))
        must = not _NICE_HEADER.match(m.group("h"))
        pos = m.end()
    segments.append((job_text[pos:], must))

    out: list[tuple[str, bool]] = []
    for segment, seg_must in segments:
        for sentence in re.split(r"(?<=[.;!\n])\s+", segment):
            if sentence.strip():
                out.append((sentence, seg_must and not _NICE_INLINE.search(sentence)))
    return out


def job_requirements(job_text: str, extractor: Extractor) -> dict[str, bool]:
    """Map each skill in the job description to True (must-have) or False (nice-to-have)."""
    reqs: dict[str, bool] = {}
    for segment, must in requirement_segments(job_text):
        for name in extractor.extract(segment).names():
            reqs[name] = reqs.get(name, False) or must
    return reqs


def match(
    resume_text: str,
    job_text: str,
    extractor: Extractor | None = None,
    similarity: Similarity | None = None,
    taxonomy: Taxonomy | None = None,
) -> MatchResult:
    extractor = extractor or LexicalExtractor()
    similarity = similarity or get_similarity()
    taxonomy = taxonomy or load_taxonomy()

    have = extractor.extract(resume_text).names()
    reqs = job_requirements(job_text, extractor)

    earned = possible = 0.0
    matched, substituted, missing_must, missing_nice = [], [], [], []
    for skill, must in sorted(reqs.items()):
        weight = MUST_WEIGHT if must else NICE_WEIGHT
        possible += weight
        if skill in have:
            earned += weight
            matched.append(skill)
            continue
        substitute = next((h for h in sorted(have) if taxonomy.substitutable(skill, h)), None)
        if substitute:
            earned += weight * SUBSTITUTE_CREDIT
            substituted.append(Substitution(required=skill, has=substitute))
        else:
            (missing_must if must else missing_nice).append(skill)

    skill_score = earned / possible if possible else 0.0
    text_sim = similarity.score(resume_text, job_text)
    score = 100 * (SKILL_SHARE * skill_score + (1 - SKILL_SHARE) * text_sim)
    return MatchResult(
        score=round(score, 1),
        skill_score=round(skill_score, 3),
        text_similarity=round(text_sim, 3),
        similarity_backend=similarity.name,
        matched=matched,
        substituted=substituted,
        missing_must=missing_must,
        missing_nice=missing_nice,
        resume_skills=sorted(have),
        job_must=sorted(k for k, v in reqs.items() if v),
        job_nice=sorted(k for k, v in reqs.items() if not v),
    )


def gap_report(result: MatchResult) -> str:
    """Human-readable summary used by the CLI and the MCP server."""
    lines = [f"Fit score: {result.score}/100 (skills {result.skill_score:.0%}, text {result.text_similarity:.0%})"]
    if result.matched:
        lines.append("Matched: " + ", ".join(result.matched))
    if result.substituted:
        lines.append("Close substitutes: " + ", ".join(f"{s.has} for {s.required}" for s in result.substituted))
    if result.missing_must:
        lines.append("Missing must-haves: " + ", ".join(result.missing_must))
    if result.missing_nice:
        lines.append("Missing nice-to-haves: " + ", ".join(result.missing_nice))
    return "\n".join(lines)
