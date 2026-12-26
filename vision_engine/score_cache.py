"""
A bounded score cache that a batch pass can fill ahead of the row loop.

Why this exists rather than ``functools.lru_cache``. A workbook is classified
one row at a time so the UI can report progress and a single bad row cannot
take the run down. But sklearn's cost is per CALL, not per sample: one row
through a 117-estimator one-vs-rest head spends almost all of its time
re-validating the input and sniffing its type, not multiplying. Measured on a
real workbook, 200 rows produced 1.57 million ``inspect._shadowed_dict`` calls
while the actual sparse matrix arithmetic took 0.48 s of roughly ten.

Scoring many texts in ONE call and answering the row loop from a cache is the
same arithmetic for a fraction of the overhead -- and it is the same arithmetic
exactly, not approximately: batched and per-row results were compared over 400
real rows on all three heads and were bit-identical, ``max|diff| == 0.0``. A
cache filled this way therefore cannot change an answer.

``lru_cache`` cannot be filled from outside, which is the whole requirement, so
this is a small explicit cache instead.

Nothing here may raise into a classification run: a warm pass that fails simply
leaves the cache empty and the row loop scores as it always did.
"""
from __future__ import annotations

from typing import Any, Dict, Hashable, Iterable, List, Optional

# Distinct from None, so a genuinely empty score list is still a cache HIT
# rather than being recomputed on every row that shares the text.
MISSING = object()


class ScoreCache:
    """
    Bounded, insertion-ordered, and pre-fillable.

    Eviction is oldest-first rather than least-recently-used. That is the right
    policy here and not a simplification: entries are written by a warm pass
    for one chunk of rows and read by the loop over that same chunk, so age and
    usefulness line up. Keep ``maxsize`` comfortably above the chunk size or a
    warm pass will evict its own earliest entries before the loop reaches them.
    """

    __slots__ = ("_entries", "_maxsize", "hits", "misses", "warmed")

    def __init__(self, maxsize: int) -> None:
        self._entries: Dict[Hashable, Any] = {}
        self._maxsize = max(int(maxsize), 1)
        self.hits = 0
        self.misses = 0
        self.warmed = 0

    def get(self, key: Hashable) -> Any:
        """The cached value, or ``MISSING``."""
        value = self._entries.get(key, MISSING)
        if value is MISSING:
            self.misses += 1
        else:
            self.hits += 1
        return value

    def put(self, key: Hashable, value: Any) -> None:
        if key in self._entries:
            self._entries[key] = value
            return
        if len(self._entries) >= self._maxsize:
            # dicts preserve insertion order, so the first key is the oldest.
            self._entries.pop(next(iter(self._entries)))
        self._entries[key] = value

    def contains(self, key: Hashable) -> bool:
        """Membership without touching the hit/miss counters."""
        return key in self._entries

    def clear(self) -> None:
        self._entries.clear()
        self.hits = self.misses = self.warmed = 0

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def __len__(self) -> int:
        return len(self._entries)

    def info(self) -> Dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "warmed": self.warmed,
            "size": len(self._entries),
            "maxsize": self._maxsize,
        }


def pending_texts(cache: ScoreCache, key_for, texts: Iterable[str]) -> List[str]:
    """
    The distinct texts in ``texts`` that ``cache`` cannot already answer.

    ``key_for`` builds the cache key for a text and MUST be the same function
    the writer uses. It is a parameter rather than a convention because the
    first version of this built the key one way here and another way in
    ``put``: nothing was ever answered from cache across batches, every chunk
    silently rescored what the last one had already done, and no answer was
    wrong so nothing failed. Passing the key function makes the two sides
    impossible to write differently.

    Order-preserving and de-duplicated, because a workbook repeats itself and
    scoring one string twice inside a single batch is exactly the waste this
    module exists to remove. Lookups here deliberately do not move the hit and
    miss counters: this is bookkeeping for the warm pass, not row work.
    """
    seen = set()
    pending: List[str] = []
    for text in texts:
        if text in seen:
            continue
        seen.add(text)
        if not cache.contains(key_for(text)):
            pending.append(text)
    return pending
