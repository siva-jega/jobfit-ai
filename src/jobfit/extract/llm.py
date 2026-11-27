"""Grounded LLM skill extraction with structured outputs.

The model returns JSON that must match a schema: a list of {name, evidence}.
Every skill is then *grounded*: its evidence must be a verbatim span of the
input text, or the skill is dropped and counted as a hallucination. Surviving
names are mapped onto the taxonomy; anything the taxonomy does not know is kept
in `unmapped` rather than silently discarded.

Works with any OpenAI-compatible endpoint, including a local Ollama server
(free, no API key): set JOBFIT_LLM_BASE_URL=http://localhost:11434/v1.
"""

from __future__ import annotations

import os
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from jobfit.extract.base import Extraction, ExtractionError, SkillMention
from jobfit.taxonomy import Taxonomy, load_taxonomy

SYSTEM_PROMPT = """You extract technical skills from resumes and job descriptions.

Rules:
- Return only skills that are explicitly written in the text. Do not infer.
- Technical skills only: languages, frameworks, libraries, databases, cloud services,
  tools, and technical concepts (e.g. "retrieval-augmented generation", "A/B testing").
- Ignore soft skills, job titles, company names, and degrees.
- For each skill return:
  - name: the skill as it is commonly written (e.g. "PostgreSQL", "Kubernetes")
  - evidence: the exact substring of the text that mentions it, copied verbatim
"""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "skills": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "evidence": {"type": "string"}},
                "required": ["name", "evidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["skills"],
    "additionalProperties": False,
}


class _LLMSkill(BaseModel):
    name: str
    evidence: str


class _LLMSkills(BaseModel):
    skills: list[_LLMSkill]


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


class LLMExtractor:
    name = "llm"

    def __init__(
        self,
        client: Any | None = None,
        model: str | None = None,
        taxonomy: Taxonomy | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ):
        self.taxonomy = taxonomy or load_taxonomy()
        self.model = model or os.getenv("JOBFIT_LLM_MODEL", "gpt-4o-mini")
        if client is None:
            from openai import OpenAI

            base_url = base_url or os.getenv("JOBFIT_LLM_BASE_URL")
            api_key = api_key or os.getenv("OPENAI_API_KEY") or ("ollama" if base_url else None)
            client = OpenAI(base_url=base_url, api_key=api_key)
        self.client = client

    def _call(self, text: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "skills", "schema": SCHEMA, "strict": True},
            },
        )
        return resp.choices[0].message.content or ""

    def extract(self, text: str) -> Extraction:
        raw = self._call(text)
        try:
            parsed = _LLMSkills.model_validate_json(raw)
        except ValidationError as exc:
            raise ExtractionError(f"LLM output did not match the schema: {exc.errors()[:2]}") from exc
        return self.ground(text, parsed)

    def ground(self, text: str, parsed: _LLMSkills) -> Extraction:
        haystack = _squash(text)
        found: dict[str, SkillMention] = {}
        unmapped: list[str] = []
        dropped: list[str] = []
        for item in parsed.skills:
            evidence = _squash(item.evidence)
            if not evidence or evidence not in haystack:
                dropped.append(item.name)
                continue
            canonical = self.taxonomy.canonical(item.name) or self.taxonomy.canonical(item.evidence)
            if canonical is None:
                if item.name not in unmapped:
                    unmapped.append(item.name)
                continue
            found.setdefault(
                canonical,
                SkillMention(name=canonical, evidence=item.evidence, category=self.taxonomy.category(canonical)),
            )
        for name in list(found):
            for parent in self.taxonomy.skills[name].implies:
                found.setdefault(
                    parent,
                    SkillMention(
                        name=parent,
                        evidence=found[name].evidence,
                        category=self.taxonomy.category(parent),
                        implied=True,
                    ),
                )
        return Extraction(extractor=self.name, skills=list(found.values()), unmapped=unmapped, dropped=dropped)
