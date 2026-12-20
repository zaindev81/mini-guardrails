"""A tiny dependency-free vector index (TF-IDF over words + character trigrams).

Stands in for the embedding search NeMo Guardrails uses to find the user-intent
examples and knowledge-base chunks closest to a message. Character trigrams make
it work for languages written without spaces, such as Japanese.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


def features(text: str) -> Counter[str]:
    norm = " ".join(unicodedata.normalize("NFKC", text).lower().split())
    feats: Counter[str] = Counter(f"w:{w}" for w in re.findall(r"\w+", norm))
    padded = f" {norm} "
    feats.update(f"c:{padded[i:i + 3]}" for i in range(len(padded) - 2))
    return feats


@dataclass(frozen=True)
class Match(Generic[T]):
    text: str
    payload: T
    score: float


class SimilarityIndex(Generic[T]):
    def __init__(self, items: list[tuple[str, T]]):
        self._items = items
        doc_feats = [features(text) for text, _ in items]
        df: Counter[str] = Counter()
        for f in doc_feats:
            df.update(f.keys())
        n = len(items)
        self._idf_default = math.log(1 + n) + 1
        self._idf = {k: math.log((1 + n) / (1 + v)) + 1 for k, v in df.items()}
        self._vectors = [self._weigh(f) for f in doc_feats]

    def __len__(self) -> int:
        return len(self._items)

    def _weigh(self, feats: Counter[str]) -> tuple[dict[str, float], float]:
        vec = {k: v * self._idf.get(k, self._idf_default) for k, v in feats.items()}
        return vec, math.sqrt(sum(x * x for x in vec.values()))

    def search(self, query: str, k: int = 5) -> list[Match[T]]:
        qvec, qnorm = self._weigh(features(query))
        if qnorm == 0:
            return []
        scored = []
        for (text, payload), (vec, norm) in zip(self._items, self._vectors):
            if norm == 0:
                continue
            dot = sum(w * vec.get(key, 0.0) for key, w in qvec.items())
            scored.append(Match(text, payload, dot / (qnorm * norm)))
        scored.sort(key=lambda m: m.score, reverse=True)
        return scored[:k]
