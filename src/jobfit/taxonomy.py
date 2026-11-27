"""Skill taxonomy: canonical skill names, aliases, categories and implications.

The taxonomy is the single source of truth for what counts as a skill. Every
extractor maps what it finds onto these canonical names, which is what makes
extractors comparable in the eval harness.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

from rapidfuzz import fuzz, process

# Categories where two different skills are close substitutes. A resume with
# Milvus is a partial match for a job asking for Pinecone; a resume with React
# is not a partial match for a job asking for Go.
SUBSTITUTABLE_CATEGORIES = frozenset(
    {
        "vector_db",
        "database",
        "llm_framework",
        "llm_provider",
        "llm_serving",
        "ml_framework",
        "llm_observability",
        "observability",
        "messaging",
        "web_framework",
        "cloud",
        "data_platform",
    }
)


def normalize(text: str) -> str:
    """Lowercase, strip accents and collapse whitespace. Keeps + # . / & - for C++, CI/CD, W&B."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^\w+#./&\- ]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class Skill:
    name: str
    category: str
    aliases: tuple[str, ...] = ()
    case_sensitive: tuple[str, ...] = ()
    not_followed_by: tuple[str, ...] = ()
    implies: tuple[str, ...] = ()

    @property
    def insensitive_terms(self) -> tuple[str, ...]:
        """Terms matched case-insensitively (the name and aliases, unless marked case-sensitive)."""
        terms = (self.name, *self.aliases)
        return tuple(t for t in dict.fromkeys(terms) if t not in self.case_sensitive)


class Taxonomy:
    def __init__(self, skills: list[Skill]):
        self.skills: dict[str, Skill] = {s.name: s for s in skills}
        self._lookup: dict[str, str] = {}
        for s in skills:
            for term in (s.name, *s.aliases, *s.case_sensitive):
                self._lookup.setdefault(normalize(term), s.name)
        # Short keys (go, js, ml) are too ambiguous for fuzzy matching.
        self._fuzzy_keys = [k for k in self._lookup if len(k) >= 5]

    def __contains__(self, name: str) -> bool:
        return name in self.skills

    def __len__(self) -> int:
        return len(self.skills)

    def canonical(self, term: str, fuzzy_threshold: float = 90) -> str | None:
        """Map a free-text skill name (e.g. from an LLM) to a canonical name, or None."""
        key = normalize(term)
        if not key:
            return None
        if key in self._lookup:
            return self._lookup[key]
        for suffix in (" api", " apis", " framework", " library", " sdk", ".js", "js"):
            if key.endswith(suffix) and key[: -len(suffix)].strip() in self._lookup:
                return self._lookup[key[: -len(suffix)].strip()]
        if len(key) < 5:
            return None
        hit = process.extractOne(key, self._fuzzy_keys, scorer=fuzz.ratio, score_cutoff=fuzzy_threshold)
        return self._lookup[hit[0]] if hit else None

    def category(self, name: str) -> str | None:
        skill = self.skills.get(name)
        return skill.category if skill else None

    def substitutable(self, a: str, b: str) -> bool:
        """True when a and b are different skills that can stand in for each other."""
        if a == b:
            return False
        cat = self.category(a)
        return cat is not None and cat == self.category(b) and cat in SUBSTITUTABLE_CATEGORIES

    def with_implied(self, names: set[str]) -> set[str]:
        """Add parents implied by children: AWS Lambda -> AWS, pgvector -> PostgreSQL."""
        out = set(names)
        for name in names:
            skill = self.skills.get(name)
            if skill:
                out.update(skill.implies)
        return out


@lru_cache(maxsize=1)
def load_taxonomy() -> Taxonomy:
    raw = json.loads(resources.files("jobfit.data").joinpath("skills.json").read_text())
    skills = [
        Skill(
            name=s["name"],
            category=s["category"],
            aliases=tuple(s.get("aliases", ())),
            case_sensitive=tuple(s.get("case_sensitive", ())),
            not_followed_by=tuple(s.get("not_followed_by", ())),
            implies=tuple(s.get("implies", ())),
        )
        for s in raw["skills"]
    ]
    return Taxonomy(skills)
