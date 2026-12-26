"""
Suggest-only normalization of free-text values against a CLOSED vocabulary.

The governing constraint, in the user's words: *"do it only if we are 100
percent sure, as sometimes doing it without considering it's already right is
wrong."* That shapes the whole module:

1.  **A value already in the vocabulary is returned unchanged, full stop.**
    This is checked first and cheaply, and it is the case that matters most --
    "correcting" something already correct is the failure mode to avoid.
2.  **Deterministic stages run before the LLM ever sees a value.** Exact match,
    case/punctuation folding, abbreviation expansion and gated fuzzy matching
    resolve the overwhelming majority. The LLM is a last resort for the
    remainder, and only against the same closed vocabulary.
3.  **Nothing is ever applied.** Every function returns a Suggestion; writing it
    into a diagnostic column beside the original is the caller's job. No code
    path here mutates a row.
4.  **Identifier fields are never touched.** Changing one character of a
    drawing number or unique id corrupts an identifier, so those fields refuse
    before any matching happens.

Ambiguity is refusal, not a coin flip: when two vocabulary entries match a
value equally well, no suggestion is made. That mirrors the tie-refusal the
zero-shot building matcher already uses.
"""
from __future__ import annotations

import difflib
import logging
import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

logger = logging.getLogger(__name__)

# Fields whose characters carry meaning position by position. A "correction"
# here is data corruption, so they are refused before any matching runs.
PROTECTED_FIELDS = frozenset({"drawing_number", "unique_id", "drawing number", "unique id"})

# Fields the normalizer is allowed to look at. Free text only.
DEFAULT_FIELDS = ("description", "site", "project")

# A field can hold several values at once. This is the separator the rest of
# the engine already uses for exactly that -- building_artifact.EXPORT_SEPARATOR
# writes it, org_taxonomy_fetch and service both split on it -- and a value
# holding one is a LIST, never a sentence. See _normalize_parts.
MULTI_VALUE_SEPARATOR = ";"

METHOD_CASE = "case"
METHOD_ABBREVIATION = "abbreviation"
METHOD_FUZZY = "fuzzy"
METHOD_LLM = "llm"
# Reported when a multi-value field had more than one kind of correction in it.
METHOD_PARTS = "parts"

# Gate constants, carried over from _is_valid_fuzzy_match in classify.py, which
# was tuned against real OCR false positives.
MIN_LENGTH_RATIO = 0.6
MIN_CHAR_OVERLAP = 0.5
MIN_VALUE_CHARS = 3

# Words too common to be evidence of anything. A short generic value fuzzy
# matching a vocabulary entry is noise, not a correction.
_STOPWORDS = frozenset(
    {
        "and", "the", "for", "all", "new", "old", "not", "any", "one", "two",
        "plan", "plans", "detail", "details", "general", "misc", "other",
        "typical", "existing", "proposed", "level", "area", "room", "floor",
    }
)

_PUNCT = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class Candidate:
    """
    One vocabulary entry offered for review, with how well it scored.

    Deliberately NOT a Suggestion. A Suggestion is what this module is willing
    to propose unattended, and it exists only after the gate and the tie
    refusal have both been satisfied. A Candidate is what a person is shown so
    they can decide, which is a different question with a different answer --
    see ``rank_candidates``.
    """

    value: str
    score: float


@dataclass(frozen=True)
class Suggestion:
    """
    A proposed correction. Never applied by this module.

    ``score`` is a similarity in [0, 1] for fuzzy matches, and 1.0 for the
    deterministic stages, which only ever fire on an exact post-fold match.
    """

    original: str
    suggested: str
    method: str
    score: float
    field: str = ""

    def as_note(self) -> str:
        """One-line explanation for the diagnostic column."""
        return f"{self.suggested} ({self.method} {self.score:.2f})"


def is_missing(value) -> bool:
    """
    True for an empty spreadsheet cell, whatever flavour of missing it is.

    Three of them reach us and none can be tested the same way:

    * ``None``;
    * ``float('nan')`` and ``pandas.NaT``, which are unequal to themselves --
      and TRUTHY, which is why ``str(value or "")`` renders them as the words
      "nan" and "NaT" and hands them to the matcher as if they were names;
    * ``pandas.NA``, which answers a comparison with NA rather than a bool, so
      ``value != value`` RAISES rather than returning True. A guard that
      crashes on a missing value is worse than one that mislabels it.

    Defined here, in the module that owns text semantics, and imported by
    ``building_zeroshot`` rather than copied into it. Two definitions of
    "missing" drift, and this session already produced one bug from exactly
    that -- a cache key built one way by the reader and another by the writer.
    """
    if value is None:
        return True
    try:
        return bool(value != value)
    except (TypeError, ValueError):
        # Cannot say whether it equals itself, so it is not something we can
        # match on either. pandas.NA lands here.
        return True


def as_text(value) -> str:
    """
    A value as trimmed text, with a missing spreadsheet cell as blank.

    Every entry point here has to use this rather than ``str(value or "")``.
    The difference only shows up on ``float('nan')``, which is truthy and
    stringifies to "nan" -- and stringifying BEFORE folding is what kept the
    bug alive after ``fold`` itself was guarded: fold then received the string
    "nan" and folded it perfectly correctly.
    """
    return "" if is_missing(value) else str(value).strip()


def fold(value: str) -> str:
    """
    Lowercase, strip punctuation, collapse whitespace.

    A missing spreadsheet cell folds to nothing, NOT to the word "nan".
    ``float('nan')`` is TRUTHY and stringifies to "nan", so the obvious
    ``str(value or "")`` hands three real letters to every matcher downstream.
    Guarding at this primitive rather than at each caller is deliberate: the
    boundary version of this fix was applied to normalize_run and the same bug
    was still live in rank_candidates, which has no gate to hide behind and
    was ranking an empty cell against the vocabulary.

    ``value != value`` is true for NaN and NaT and for nothing else, so a
    legitimate number still folds normally.
    """
    if is_missing(value):
        return ""
    return _PUNCT.sub(" ", str(value).strip().lower()).strip()


def is_protected(field_name: str) -> bool:
    return (field_name or "").strip().lower() in PROTECTED_FIELDS


def build_index(vocabulary: Iterable[str]) -> dict:
    """
    Map folded form -> canonical spelling.

    First spelling wins on collision, so a vocabulary that lists the same
    concept twice with different punctuation resolves deterministically.
    """
    index: dict = {}
    for entry in vocabulary or ():
        text = str(entry or "").strip()
        if not text:
            continue
        index.setdefault(fold(text), text)
    return index


def is_already_correct(value: str, index: dict) -> bool:
    """
    True when the value needs no correction at all.

    Deliberately generous: a value that differs from the vocabulary only in
    case or punctuation still counts as correct for the purpose of "leave it
    alone", and only produces a suggestion when the caller has asked for
    canonical casing.
    """
    return fold(value) in index


def normalize_value(
    value: str,
    vocabulary: Sequence[str],
    *,
    field_name: str = "",
    abbreviations: Optional[dict] = None,
    client=None,
    min_similarity: float = 0.0,
    canonicalize_case: bool = False,
) -> Optional[Suggestion]:
    """
    Return a Suggestion, or None when the value should be left alone.

    ``client`` is an optional LlmClient. It is consulted ONLY when every
    deterministic stage has declined, and its answer is discarded unless it is
    a member of ``vocabulary``. Passing None disables that stage entirely,
    which is also what happens when the service is unreachable -- so the
    deterministic result is identical either way.

    ``canonicalize_case`` turns on the one stage that fires for a value that is
    already semantically right: proposing the vocabulary's own spelling for
    "eaton building" -> "Eaton Building". Off by default, because for most
    callers that is churn rather than a correction.
    """
    text = as_text(value)
    if not text or is_protected(field_name):
        return None

    # A multi-value field is corrected component by component, never as one
    # string. Everything below this line assumes a single value.
    if MULTI_VALUE_SEPARATOR in text:
        return _normalize_parts(
            text,
            vocabulary,
            field_name=field_name,
            abbreviations=abbreviations,
            client=client,
            min_similarity=min_similarity,
            canonicalize_case=canonicalize_case,
        )

    index = build_index(vocabulary)
    if not index:
        return None

    folded = fold(text)
    if not folded:
        return None

    # Stage 1 -- already right. The most important branch in the module.
    if folded in index:
        canonical = index[folded]
        if canonicalize_case and canonical != text:
            return Suggestion(text, canonical, METHOD_CASE, 1.0, field_name)
        return None

    # Values this short carry too little signal for any downstream stage.
    if len(folded) < MIN_VALUE_CHARS or folded in _STOPWORDS:
        return None

    # Stage 2 -- abbreviation expansion, accepted only when it lands exactly
    # on a vocabulary entry. A near miss is not evidence.
    expanded = _expand(folded, abbreviations)
    if expanded != folded and expanded in index:
        return Suggestion(text, index[expanded], METHOD_ABBREVIATION, 1.0, field_name)

    # Stage 3 -- gated fuzzy match against the closed vocabulary.
    fuzzy = _fuzzy_match(folded, index, min_similarity=min_similarity)
    if fuzzy is not None:
        canonical, score = fuzzy
        return Suggestion(text, canonical, METHOD_FUZZY, score, field_name)

    # Stage 4 -- the LLM, for what nothing deterministic could resolve.
    return _llm_match(text, index, field_name=field_name, client=client)


def _normalize_parts(
    text: str,
    vocabulary: Sequence[str],
    *,
    field_name: str,
    abbreviations: Optional[dict],
    client,
    min_similarity: float,
    canonicalize_case: bool,
) -> Optional[Suggestion]:
    """
    Correct the components of a multi-value field, one at a time.

    ``Level 2;C`` is a list -- level 2, wing C -- not a sentence. Folded whole,
    the ";" became a space, and difflib scored "level 2 c" at 0.88 against the
    vocabulary entry "Level 2": through the gate, and the "correction" on offer
    was to delete the wing. Measured on a real 1,429-row workbook that fired on
    645 rows and was wrong on every one of them, which is the opposite of the
    rule this module is built around.

    So each component is checked on its own and the value is reassembled in
    place. A component nothing was proposed for is copied back verbatim,
    spacing included, and the components are rejoined with the separator they
    arrived with -- so the count cannot change. That makes "drop the wing"
    impossible to express rather than merely unlikely.

    A single-character wing is left alone by the existing MIN_VALUE_CHARS gate,
    which is the right answer: one character carries too little signal to
    correct safely, and refusing costs nothing here.
    """
    parts = text.split(MULTI_VALUE_SEPARATOR)
    rebuilt: list = []
    scores: list = []
    methods: list = []
    for part in parts:
        stripped = part.strip()
        suggestion = (
            normalize_value(
                stripped,
                vocabulary,
                field_name=field_name,
                abbreviations=abbreviations,
                client=client,
                min_similarity=min_similarity,
                canonicalize_case=canonicalize_case,
            )
            if stripped
            else None
        )
        # A replacement carrying the separator would splice an extra component
        # in and break the count invariant -- the very thing this function
        # exists to guarantee. Measured: a vocabulary holding "Level 3;Rf"
        # turned "Level 3;A" into "Level 3;Rf;A". Refuse rather than reshape.
        if suggestion is None or MULTI_VALUE_SEPARATOR in suggestion.suggested:
            rebuilt.append(part)
            continue
        # Only the name inside the component changes; its own padding survives.
        rebuilt.append(part.replace(stripped, suggestion.suggested, 1))
        scores.append(suggestion.score)
        methods.append(suggestion.method)

    if not scores:
        return None
    combined = MULTI_VALUE_SEPARATOR.join(rebuilt)
    if combined == text:
        return None
    method = methods[0] if len(set(methods)) == 1 else METHOD_PARTS
    # The weakest component decides: a compound value is only as trustworthy as
    # its least certain part.
    return Suggestion(text, combined, method, min(scores), field_name)


def rank_candidates(
    value: str,
    vocabulary: Sequence[str],
    *,
    limit: int = 5,
    field_name: str = "",
) -> List[Candidate]:
    """
    The closest vocabulary entries to ``value``, best first, for human review.

    The same similarity ``_fuzzy_match`` uses, with its two refusals removed on
    purpose:

    * **No gate.** The length-ratio, character-overlap and similarity floors
      exist to stop the module proposing a correction nobody asked for. A
      person reading a score of 0.42 needs no protection from it; hiding the
      row instead leaves them with an empty dropdown and no way to act.
    * **No tie refusal.** ``_fuzzy_match`` returns nothing when two entries
      score equally, because code cannot choose between them. That is exactly
      the case a human most wants to see, so a tie is shown as two rows here.

    A value already in the vocabulary returns nothing: there is nothing to
    decide. Identifier fields refuse, as everywhere else in this module.
    """
    text = as_text(value)
    if not text or is_protected(field_name):
        return []
    index = build_index(vocabulary)
    if not index:
        return []
    folded = fold(text)
    if not folded or folded in index:
        return []

    scored = [
        (difflib.SequenceMatcher(None, folded, candidate).ratio(), canonical)
        for candidate, canonical in index.items()
        if candidate
    ]
    # Ranked by score, then by name, so a tie has a stable order rather than
    # whichever way the dict happened to be built.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [
        Candidate(value=canonical, score=float(score))
        for score, canonical in scored[: max(int(limit), 0)]
    ]


def _expand(folded: str, abbreviations: Optional[dict]) -> str:
    if not abbreviations:
        return folded
    tokens = folded.split()
    lowered = {str(k).strip().lower(): str(v).strip().lower()
               for k, v in abbreviations.items() if str(k).strip()}
    changed = [lowered.get(token, token) for token in tokens]
    return " ".join(" ".join(changed).split())


def _fuzzy_match(
    folded: str, index: dict, *, min_similarity: float
) -> Optional[tuple]:
    """
    Best vocabulary entry for ``folded``, or None.

    Applies the four-way false-positive gate from classify.py -- length ratio,
    character overlap, length-scaled similarity floor -- and then refuses on a
    tie, because two equally good answers means we do not know the answer.
    """
    scored = []
    for candidate_folded, canonical in index.items():
        if not candidate_folded:
            continue
        ratio = _length_ratio(folded, candidate_folded)
        if ratio < MIN_LENGTH_RATIO:
            continue
        if _char_overlap(folded, candidate_folded) < MIN_CHAR_OVERLAP:
            continue
        similarity = difflib.SequenceMatcher(None, folded, candidate_folded).ratio()
        floor = max(min_similarity, _similarity_floor(candidate_folded))
        if similarity < floor:
            continue
        scored.append((similarity, canonical))

    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], item[1]))
    best_score, best = scored[0]
    if len(scored) > 1 and abs(scored[1][0] - best_score) < 1e-9:
        logger.debug("Refusing ambiguous normalization for %r", folded)
        return None
    return best, best_score


def _similarity_floor(candidate: str) -> float:
    """Shorter strings need to match harder; a two-edit gap means less."""
    if len(candidate) <= 4:
        return 0.85
    if len(candidate) <= 6:
        return 0.80
    return 0.75


def _length_ratio(left: str, right: str) -> float:
    longest = max(len(left), len(right))
    return (min(len(left), len(right)) / longest) if longest else 0.0


def _char_overlap(left: str, right: str) -> float:
    left_chars, right_chars = set(left), set(right)
    union = left_chars | right_chars
    return (len(left_chars & right_chars) / len(union)) if union else 0.0


def _llm_match(
    text: str, index: dict, *, field_name: str, client
) -> Optional[Suggestion]:
    if client is None:
        return None
    vocabulary = list(index.values())
    try:
        result = client.normalize(text, vocabulary, field_name=field_name)
    except Exception as exc:  # pragma: no cover - client already swallows
        logger.warning("LLM normalize raised; ignoring | %s", exc)
        return None
    if not getattr(result, "ok", False):
        return None

    answer = str(result.value or "").strip()
    if not answer:
        return None
    # The vocabulary is closed. An answer outside it is discarded, however
    # plausible -- that is what makes the grammar constraint enforceable here
    # rather than merely requested in a prompt.
    canonical = index.get(fold(answer))
    if canonical is None:
        logger.info("Discarding out-of-vocabulary LLM answer %r", answer)
        return None
    if fold(canonical) == fold(text):
        return None
    return Suggestion(text, canonical, METHOD_LLM, 1.0, field_name)


def normalize_rows(
    rows: Sequence[dict],
    vocabulary: Sequence[str],
    *,
    fields: Sequence[str] = DEFAULT_FIELDS,
    abbreviations: Optional[dict] = None,
    client=None,
) -> list:
    """
    Suggestions for a batch of rows. Returns a list parallel to ``rows``,
    each entry a {field: Suggestion} dict -- empty when nothing is proposed.

    Rows are never modified.
    """
    index_vocabulary = list(vocabulary or ())
    out = []
    for row in rows:
        found = {}
        for field_name in fields:
            if is_protected(field_name):
                continue
            suggestion = normalize_value(
                row.get(field_name, ""),
                index_vocabulary,
                field_name=field_name,
                abbreviations=abbreviations,
                client=client,
            )
            if suggestion is not None:
                found[field_name] = suggestion
        out.append(found)
    return out
