"""
Strip title-block noise from OCR before discipline keyword scoring only.
Summaries should use unfiltered cleaned OCR from the caller when desired.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Sequence, Set, Tuple

# Lines that look like sheet content — do not strip as neighbor filler
_DRAWING_NOTE_MARKERS = re.compile(
    r"\b("
    r"scale|typ\.?|detail|section|elevat|ref\.?|dwg|drawing|sheet|"
    r"plan|schedule|note|legend|demolition|existing|new work"
    r")\b",
    re.IGNORECASE,
)


def _line_strong_contact(line: str) -> bool:
    """Tel/Fax/URL/email — high confidence consultant contact (not bare 'phone' in notes)."""
    s = line.strip()
    if not s:
        return False
    patterns = [
        r"(?i)\btel\.?\b",
        r"(?i)\bfax\b",
        r"(?i)\bphone\b\s*[:.]?\s*[\d+().\s-]{7,}",
        r"(?i)\bmobile\b\s*[:.]?\s*[\d+().\s-]{7,}",
        r"[\w.+-]+@[\w.-]+\.\w{2,}",
        r"\bwww\.",
        r"https?://",
    ]
    return any(re.search(p, s) for p in patterns)


def _line_address_like(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if re.search(r"(?i)\bp\.?\s*o\.?\s*box\b", s):
        return True
    # Line-start mailbox / suite box (avoid "Junction Box 12" on same line)
    if re.search(r"(?i)^\s*(?:p\.?\s*o\.?\s*)?box\s+\d+", s):
        return True
    if re.search(r"(?i)\b[A-Z]{2}\s*--?\s*[\d\s-]{4,}", s):
        return True
    # Omit standalone US ZIP: matches drawing/sheet numbers too often.
    if re.search(
        r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*,\s*[A-Za-z][A-Za-z\s]{2,60}$", s
    ):
        return True
    if re.search(
        r"(?i)\b(street|st\.|avenue|ave\.|road|rd\.|drive|dr\.|boulevard|blvd\.)\b",
        s,
    ) and re.search(r"\d", s):
        return True
    return False


def _line_firm_boilerplate(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    return bool(
        re.search(
            r"(?i)\b[\w\s&,'\-.]+\s+"
            r"(architects?|engineers?|associates?|consultants?)\s+"
            r"(incorporated|inc\.?|llc|llp|ltd\.?|limited|corp\.?|corporation|"
            r"p\.?c\.?|p\.?l\.?l\.?c\.?)\b",
            s,
        )
    )


def strip_consultant_firm_boilerplate(text: str) -> str:
    """Remove lines that look like firm name + legal suffix (e.g. Architects Inc.)."""
    if not text or not text.strip():
        return ""
    out_lines: List[str] = []
    for line in text.splitlines():
        if _line_firm_boilerplate(line):
            continue
        out_lines.append(line)
    return "\n".join(out_lines).strip()


def strip_contact_address_blocks(text: str) -> str:
    """
    Remove contact/address blocks (Tel/Fax, box/postal, city/country lines).
    Uses **local** clusters only: two distant false positives no longer wipe the whole OCR.

    A cluster is removed only if it contains Tel/Fax/phone-with-number/email/URL
    OR at least two address-like lines in the same span (per plan §2).
    """
    if not text or not text.strip():
        return ""

    lines = text.splitlines()
    n = len(lines)
    if n == 0:
        return ""

    seed_indices: List[int] = []
    for i, line in enumerate(lines):
        if _line_strong_contact(line) or _line_address_like(line):
            seed_indices.append(i)

    if not seed_indices:
        return text.strip()

    # Cluster seeds separated by at most 3 line indices (one or two filler lines between).
    clusters: List[List[int]] = []
    cur = [seed_indices[0]]
    for j in range(1, len(seed_indices)):
        prev_i, this_i = seed_indices[j - 1], seed_indices[j]
        if this_i - prev_i <= 3:
            cur.append(this_i)
        else:
            clusters.append(cur)
            cur = [this_i]
    clusters.append(cur)

    remove: Set[int] = set()
    for cl in clusters:
        mn_c, mx_c = min(cl), max(cl)
        block_strong = any(
            _line_strong_contact(lines[i]) for i in range(mn_c, mx_c + 1)
        )
        block_addr = sum(
            1 for i in range(mn_c, mx_c + 1) if _line_address_like(lines[i])
        )
        if not block_strong and block_addr < 2:
            continue

        for i in range(mn_c, mx_c + 1):
            remove.add(i)

        up = mn_c
        while up > 0:
            up -= 1
            t = lines[up].strip()
            if not t:
                break
            if _DRAWING_NOTE_MARKERS.search(t):
                break
            if len(t) > 100:
                break
            remove.add(up)

    if not remove:
        return text.strip()

    kept = [lines[i] for i in range(n) if i not in remove]
    return "\n".join(kept).strip()


_PLACEHOLDER_NORMALIZED = frozenset(
    {"", "none assigned", "nan", "none", "n/a", "tbd"}
)


def _normalize_match_key(s: str) -> str:
    t = unicodedata.normalize("NFKC", s or "")
    t = t.strip().casefold()
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def _is_metadata_placeholder(value: str) -> bool:
    return _normalize_match_key(value) in _PLACEHOLDER_NORMALIZED


def _flex_phrase_pattern(phrase: str) -> Optional[re.Pattern]:
    """
    Whitespace-flexible, case-insensitive match with conservative non-alphanumeric
    boundaries so we do not delete inside longer tokens.
    """
    words = [w for w in re.split(r"\s+", phrase.strip()) if w]
    if not words:
        return None
    escaped = [re.escape(w) for w in words]
    core = r"\s+".join(escaped)
    full = r"(?:^|(?<=[^A-Za-z0-9]))" + core + r"(?:$|(?=[^A-Za-z0-9]))"
    return re.compile(full, re.IGNORECASE | re.DOTALL)


def strip_discipline_metadata_substrings(
    ocr_text: str,
    values: Sequence[str],
    *,
    min_normalized_length: int = 12,
    enabled: bool = True,
) -> str:
    """
    Remove substrings that match row metadata (e.g. building address, architect lines)
    when they appear in OCR used for discipline classification only.

    Matching is tolerant of whitespace/case; boundaries require non-alphanumeric
    (or start/end) around the phrase. Short strings and placeholders are skipped.
    """
    if not enabled or not ocr_text or not ocr_text.strip():
        return ocr_text.strip() if ocr_text else ""

    original = ocr_text.strip()
    if not values:
        return original

    candidates: List[str] = []
    seen_norm: Set[str] = set()
    for raw in values:
        if raw is None or not str(raw).strip():
            continue
        s = str(raw).strip()
        if _is_metadata_placeholder(s):
            continue
        nk = _normalize_match_key(s)
        if len(nk) < min_normalized_length:
            continue
        if nk in seen_norm:
            continue
        seen_norm.add(nk)
        candidates.append(s)

    candidates.sort(key=lambda x: len(_normalize_match_key(x)), reverse=True)
    if not candidates:
        return original

    working = original
    max_rounds = max(3 * len(candidates), 8)
    for _ in range(max_rounds):
        changed = False
        for phrase in candidates:
            pat = _flex_phrase_pattern(phrase)
            if pat is None:
                continue
            new_w, n = pat.subn(" ", working)
            if n:
                working = re.sub(r"\s{2,}", " ", new_w).strip()
                changed = True
        if not changed:
            break

    if not working.strip() and original.strip():
        return original
    return working.strip()


# ---------------------------------------------------------------------------
# Legal / boilerplate disclaimer stripping
# ---------------------------------------------------------------------------

# Generic legal phrases present in vendor/manufacturer boilerplate.
# These are matched against lowercased, punctuation-stripped OCR tokens —
# the same normalised form produced by advanced_clean_ocr_text().
# The list is intentionally generic: it does NOT reference any specific
# client, project, or vendor name.
_DEFAULT_DISCLAIMER_SIGNALS: List[str] = [
    "not construed",
    "not to be construed",
    "provided for convenience",
    "provided customer convenience",
    "assumes no liability",
    "no liability nor",
    "fitness adequacy",
    "not a construction document",
    "not to be used for construction",
    "not intended for construction",
    "for informational purposes",
    "warranty for the fitness",
    "issued for information only",
    "not for construction",
    "this document is not",
    "no warranty",
]

# Words to include before and after the signal match when capturing the span.
# Large enough to cover a typical disclaimer sentence in cleaned OCR.
_DISCLAIMER_WORDS_BEFORE: int = 15
_DISCLAIMER_WORDS_AFTER: int = 25


def strip_disclaimer_sentences(
    text: str,
    enabled: bool = True,
    signals: Optional[List[str]] = None,
) -> Tuple[str, List[str]]:
    """
    Remove legal/boilerplate disclaimer clauses from OCR text before discipline
    scoring.  Works on cleaned, single-line, punctuation-stripped OCR (the form
    produced by advanced_clean_ocr_text).

    For each signal phrase found, a surrounding word window is removed and
    recorded as a separate span entry so callers can log each one individually
    for analysis — spans are never joined or combined here.

    Parameters
    ----------
    text:
        Cleaned OCR text (lowercase, no punctuation).
    enabled:
        Master switch; when False the text is returned unchanged with an empty
        span list.
    signals:
        Override the default signal phrase list.  Pass ``None`` to use
        ``_DEFAULT_DISCLAIMER_SIGNALS``.

    Returns
    -------
    (cleaned_text, stripped_spans)
        ``stripped_spans`` is a list of individual removed text windows, one per
        signal match found.  The list is empty when nothing was stripped.
    """
    if not enabled or not text or not text.strip():
        return (text.strip() if text else ""), []

    effective_signals = signals if signals is not None else _DEFAULT_DISCLAIMER_SIGNALS

    words = text.split()
    n = len(words)
    if n == 0:
        return "", []

    remove_mask = [False] * n
    stripped_spans: List[str] = []

    for signal in effective_signals:
        signal_tokens = signal.lower().split()
        sw = len(signal_tokens)
        if sw == 0:
            continue
        i = 0
        while i <= n - sw:
            window = [words[i + k].lower() for k in range(sw)]
            if window == signal_tokens:
                start = max(0, i - _DISCLAIMER_WORDS_BEFORE)
                end = min(n, i + sw + _DISCLAIMER_WORDS_AFTER)
                stripped_spans.append(" ".join(words[start:end]))
                for j in range(start, end):
                    remove_mask[j] = True
                i = end  # skip past the removed window
            else:
                i += 1

    if not stripped_spans:
        return text.strip(), []

    cleaned_words = [w for w, rem in zip(words, remove_mask) if not rem]
    cleaned = " ".join(cleaned_words).strip()

    # Safety: if every word was stripped (over-aggressive match), keep original.
    if not cleaned:
        return text.strip(), []

    return cleaned, stripped_spans


def detect_disclaimer_rows(
    df_path: "pd.DataFrame",
    signals: Optional[List[str]] = None,
    enabled: bool = True,
) -> Tuple["pd.Series", List[dict]]:
    """
    Identify bounding-box word rows that belong to legal/disclaimer boilerplate.

    Parameters
    ----------
    df_path:
        Per-path slice of all_bounding_box_content, sorted by Line_Number.
        Must have Word_Content and Line_Number columns.
    signals:
        Override the default signal phrase list.
    enabled:
        Master switch; when False returns an all-False mask and empty list.

    Returns
    -------
    (row_mask, stripped_spans)
        row_mask : boolean Series aligned to df_path.index
                   (True = row should be excluded from document_search)
        stripped_spans : list of dicts, one per signal match found::
            {"signal": str, "line_numbers": list, "span_text": str}
    """
    import pandas as pd  # imported here so the module has no hard pandas dep at top level

    false_mask = pd.Series(False, index=df_path.index)
    if not enabled or df_path.empty:
        return false_mask, []

    effective_signals = signals if signals is not None else _DEFAULT_DISCLAIMER_SIGNALS

    # Build a flat word list with a parallel row-index map so we can walk back
    # from a matched word position to its source DataFrame row.
    words: List[str] = []
    word_to_row_idx: List = []  # word position → DataFrame row index (df_path.index value)
    for idx, row in df_path.iterrows():
        wc = str(row["Word_Content"]) if row["Word_Content"] else ""
        for w in wc.split():
            words.append(w)
            word_to_row_idx.append(idx)

    n = len(words)
    if n == 0:
        return false_mask, []

    remove_mask_words = [False] * n
    stripped_spans: List[dict] = []

    for signal in effective_signals:
        signal_tokens = signal.lower().split()
        sw = len(signal_tokens)
        if sw == 0:
            continue
        i = 0
        while i <= n - sw:
            if [words[i + k].lower() for k in range(sw)] == signal_tokens:
                start = max(0, i - _DISCLAIMER_WORDS_BEFORE)
                end = min(n, i + sw + _DISCLAIMER_WORDS_AFTER)
                # Collect unique Line_Numbers in encounter order for traceability.
                seen_lines: dict = {}
                for j in range(start, end):
                    ln = df_path.at[word_to_row_idx[j], "Line_Number"]
                    # Plain int: a numpy scalar prints as np.int64(642) under numpy 2,
                    # and str(list) of these lands in discipline_disclaimer_line_numbers.
                    seen_lines[ln.item() if hasattr(ln, "item") else ln] = None
                stripped_spans.append(
                    {
                        "signal": signal,
                        "line_numbers": list(seen_lines.keys()),
                        "span_text": " ".join(words[start:end]),
                    }
                )
                for j in range(start, end):
                    remove_mask_words[j] = True
                i = end  # skip past removed window
            else:
                i += 1

    if not stripped_spans:
        return false_mask, []

    # Map word-level flags back to DataFrame row indices.
    remove_row_idx_set = {
        word_to_row_idx[wi]
        for wi, flag in enumerate(remove_mask_words)
        if flag
    }
    row_mask = pd.Series(
        [idx in remove_row_idx_set for idx in df_path.index],
        index=df_path.index,
    )
    return row_mask, stripped_spans


def ocr_text_for_discipline_classification(text: str, enabled: bool = True) -> str:
    """
    Chain contact/address removal then firm-line removal.
    If stripping deletes all text but the input had content, return original cleaned input
    (avoids mass TBD when heuristics are over-aggressive).
    """
    if not enabled or not text or not text.strip():
        return text.strip() if text else ""
    original = text.strip()
    t = strip_contact_address_blocks(original)
    t = strip_consultant_firm_boilerplate(t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    if not t:
        return original
    return t


def ocr_informative_ratio(text: str) -> float:
    """
    Share of OCR tokens that look like real words (alphabetic, len >= 3).

    Dimension-soup OCR from shop drawings (`-H3 PH2 25" 4 1/4" FRENCH CLEAT`)
    scores low (~0.1-0.2); real sheet text scores high (>0.4). Used to demote
    uninformative OCR so it cannot drive discipline/sub-discipline selection.
    Returns 0.0 for empty text.
    """
    tokens = re.findall(r"[^\s]+", str(text or ""))
    if not tokens:
        return 0.0
    words = sum(1 for t in tokens if len(t) >= 3 and t.isalpha())
    return words / len(tokens)


def _self_check() -> None:
    # Synthetic OCR only — illustrates structure (consultant block + drawing line), not real data.
    sample = """ACME CONSULTING GROUP
DESIGN SERVICES
Box 12, AB -- 00123
Sampletown, Atlantica
Tel. 000-000-0000
Fax 000-000-0001
ELECTRICAL ROOM LAYOUT"""

    out = ocr_text_for_discipline_classification(sample, enabled=True)
    assert "Tel" not in out and "Fax" not in out, out
    assert "Sampletown" not in out, out
    assert "DESIGN SERVICES" not in out, out
    assert "ELECTRICAL" in out.upper(), out

    firm = "Example Architects Inc.\nPOWER PANEL SCHEDULE"
    out2 = ocr_text_for_discipline_classification(firm, enabled=True)
    assert "Architects" not in out2
    assert "POWER" in out2.upper()

    assert ocr_text_for_discipline_classification(sample, enabled=False) == sample.strip()

    # Two distant one-line false positives must not erase the middle of the OCR.
    long_ocr = (
        "LEVEL 1 POWER PLAN\n"
        + "x\n" * 40
        + "Junction Box 12 noted\n"
        + "y\n" * 40
        + "reference 90210 detail\n"
        + "z\n" * 5
        + "MAIN DISCONNECT SCHEDULE"
    )
    out3 = ocr_text_for_discipline_classification(long_ocr, enabled=True)
    assert "POWER PLAN" in out3.upper(), out3
    assert "MAIN DISCONNECT" in out3.upper(), out3


if __name__ == "__main__":
    _self_check()
    print("discipline_text_filters: self-check OK")
