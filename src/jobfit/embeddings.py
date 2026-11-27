"""Text similarity backends.

- FastEmbedSimilarity: dense sentence embeddings (default BAAI/bge-small-en-v1.5,
  ONNX, CPU-friendly, no PyTorch). Downloads the model on first use.
- TfidfSimilarity: character n-gram TF-IDF. No downloads, used in tests/CI and
  as the automatic fallback when the embedding model is unavailable.

Select with JOBFIT_EMBEDDINGS=fastembed|tfidf (default: fastembed, falling back to tfidf).
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

log = logging.getLogger(__name__)


class Similarity(Protocol):
    name: str

    def score(self, a: str, b: str) -> float: ...


def _cosine(u: np.ndarray, v: np.ndarray) -> float:
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    return float(u @ v / denom) if denom else 0.0


class TfidfSimilarity:
    name = "tfidf"

    def score(self, a: str, b: str) -> float:
        if not a.strip() or not b.strip():
            return 0.0
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        m = vec.fit_transform([a, b]).toarray()
        return max(0.0, _cosine(m[0], m[1]))


class FastEmbedSimilarity:
    name = "fastembed"

    def __init__(self, model: str | None = None):
        from fastembed import TextEmbedding  # optional dependency

        self.model_name = model or os.getenv("JOBFIT_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
        self._model = TextEmbedding(self.model_name)

    def score(self, a: str, b: str) -> float:
        if not a.strip() or not b.strip():
            return 0.0
        u, v = list(self._model.embed([a, b]))
        return max(0.0, _cosine(np.asarray(u), np.asarray(v)))


@lru_cache(maxsize=1)
def get_similarity() -> Similarity:
    choice = os.getenv("JOBFIT_EMBEDDINGS", "fastembed").lower()
    if choice == "tfidf":
        return TfidfSimilarity()
    try:
        return FastEmbedSimilarity()
    except Exception as exc:  # missing extra, offline, model download blocked
        log.warning("fastembed unavailable (%s); falling back to TF-IDF similarity", exc)
        return TfidfSimilarity()
