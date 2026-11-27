from jobfit.extract.base import Extraction, ExtractionError, Extractor, SkillMention
from jobfit.extract.dictionary import DictionaryExtractor
from jobfit.extract.lexical import LexicalExtractor
from jobfit.extract.llm import LLMExtractor

EXTRACTORS = ("dictionary", "lexical", "llm")


def get_extractor(name: str = "lexical") -> Extractor:
    if name == "dictionary":
        return DictionaryExtractor()
    if name == "lexical":
        return LexicalExtractor()
    if name == "llm":
        return LLMExtractor()
    raise ValueError(f"unknown extractor {name!r}; choose from {EXTRACTORS}")


__all__ = [
    "EXTRACTORS",
    "DictionaryExtractor",
    "Extraction",
    "ExtractionError",
    "Extractor",
    "LLMExtractor",
    "LexicalExtractor",
    "SkillMention",
    "get_extractor",
]
