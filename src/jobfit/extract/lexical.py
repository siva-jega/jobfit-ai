"""Taxonomy-driven lexical extractor.

Improves on the dictionary baseline with:
- aliases and abbreviations (k8s -> Kubernetes, RAG -> Retrieval-Augmented Generation)
- case-sensitive matching for ambiguous words (Go vs "go", React vs "react", Helm vs "helm")
- negative context (Go followed by "to" is a verb, not the language)
- fuzzy matching for typos (Kubernets, Postgress)
- implied parents (AWS Lambda -> AWS)

It is deterministic, fast (sub-millisecond per document) and needs no network,
which makes it the default extractor and the regression floor in CI.
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz, process

from jobfit.extract.base import Extraction, SkillMention
from jobfit.taxonomy import Skill, Taxonomy, load_taxonomy, normalize

_B = r"(?<![A-Za-z0-9_])"
_E = r"(?![A-Za-z0-9_+])"
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9+#.\-]*[A-Za-z0-9+#]")


def _term_pattern(term: str, flags: int, not_followed_by: tuple[str, ...]) -> re.Pattern[str]:
    body = re.escape(term).replace(r"\ ", r"[\s\-]+")
    negative = ""
    for word in not_followed_by:
        if word.startswith("-"):
            negative += rf"(?!{re.escape(word)})"
        else:
            negative += rf"(?!\s+{re.escape(word)}\b)"
    return re.compile(_B + body + _E + negative, flags)


class LexicalExtractor:
    name = "lexical"

    def __init__(self, taxonomy: Taxonomy | None = None, fuzzy_threshold: float = 90):
        self.taxonomy = taxonomy or load_taxonomy()
        self.fuzzy_threshold = fuzzy_threshold
        self._patterns: list[tuple[Skill, list[re.Pattern[str]]]] = []
        fuzzy_terms: dict[str, str] = {}
        for skill in self.taxonomy.skills.values():
            pats = [_term_pattern(t, re.IGNORECASE, skill.not_followed_by) for t in skill.insensitive_terms]
            pats += [_term_pattern(t, 0, skill.not_followed_by) for t in skill.case_sensitive]
            self._patterns.append((skill, pats))
            for term in skill.insensitive_terms:
                key = normalize(term)
                # Only long single words are safe to fuzz; short ones collide (Java/Jaws).
                if len(key) >= 6 and " " not in key:
                    fuzzy_terms[key] = skill.name
        self._fuzzy_terms = fuzzy_terms
        self._fuzzy_keys = list(fuzzy_terms)

    def extract(self, text: str) -> Extraction:
        found: dict[str, SkillMention] = {}
        for skill, patterns in self._patterns:
            for pattern in patterns:
                m = pattern.search(text)
                if m:
                    found[skill.name] = SkillMention(name=skill.name, evidence=m.group(0), category=skill.category)
                    break

        # Fuzzy pass for typos, only on words that did not already match something.
        for m in _WORD.finditer(text):
            word = normalize(m.group(0))
            if len(word) < 6 or word in self._fuzzy_terms:
                continue
            hit = process.extractOne(word, self._fuzzy_keys, scorer=fuzz.ratio, score_cutoff=self.fuzzy_threshold)
            if hit:
                name = self._fuzzy_terms[hit[0]]
                if name not in found:
                    skill = self.taxonomy.skills[name]
                    found[name] = SkillMention(name=name, evidence=m.group(0), category=skill.category)

        for name in list(found):
            for parent in self.taxonomy.skills[name].implies:
                if parent not in found:
                    found[parent] = SkillMention(
                        name=parent,
                        evidence=found[name].evidence,
                        category=self.taxonomy.category(parent),
                        implied=True,
                    )
        return Extraction(extractor=self.name, skills=list(found.values()))
