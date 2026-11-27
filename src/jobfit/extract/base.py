from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field


class SkillMention(BaseModel):
    name: str = Field(description="Canonical skill name from the taxonomy")
    evidence: str = Field(description="Exact text span the skill was found in")
    category: str | None = None
    implied: bool = Field(default=False, description="Added because a child skill implies it")


class Extraction(BaseModel):
    extractor: str
    skills: list[SkillMention] = Field(default_factory=list)
    unmapped: list[str] = Field(default_factory=list, description="Skills found but not in the taxonomy")
    dropped: list[str] = Field(
        default_factory=list, description="LLM skills rejected because their evidence is not in the text"
    )

    def names(self) -> set[str]:
        return {s.name for s in self.skills}


class Extractor(Protocol):
    name: str

    def extract(self, text: str) -> Extraction: ...


class ExtractionError(RuntimeError):
    """Raised when an extractor cannot produce a valid result (e.g. malformed LLM output)."""
