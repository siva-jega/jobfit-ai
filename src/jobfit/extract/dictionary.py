"""Baseline: naive keyword dictionary.

Case-insensitive whole-word search for canonical skill names only, with no
aliases and no context rules. This mirrors a typical first-generation resume
parser (and how many simple ATS keyword filters behave), and is the baseline
the other extractors are measured against.
"""

from __future__ import annotations

import re

from jobfit.extract.base import Extraction, SkillMention
from jobfit.taxonomy import Taxonomy, load_taxonomy

_B = r"(?<![A-Za-z0-9_])"
_E = r"(?![A-Za-z0-9_])"


class DictionaryExtractor:
    name = "dictionary"

    def __init__(self, taxonomy: Taxonomy | None = None):
        self.taxonomy = taxonomy or load_taxonomy()
        self._patterns = [
            (skill, re.compile(_B + re.escape(skill.name) + _E, re.IGNORECASE))
            for skill in self.taxonomy.skills.values()
        ]

    def extract(self, text: str) -> Extraction:
        mentions = []
        for skill, pattern in self._patterns:
            m = pattern.search(text)
            if m:
                mentions.append(SkillMention(name=skill.name, evidence=m.group(0), category=skill.category))
        return Extraction(extractor=self.name, skills=mentions)
