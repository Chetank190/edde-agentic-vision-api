"""Is the summary grounded in the sheet? (the fact-check of EDDE's ``summary_bench``)

Every specific term in a summary (a number or code, an acronym, a capitalised name that does not
start a sentence, ``Level 9`` as a pair) has to appear in the sheet's own text or in the fields
the agent read. On a sheet with a text layer a sentence that has an unsupported term is dropped
from the cleaned file; the raw file keeps the whole summary and lists the terms.

On a scan there is no text layer, but the agent's own fields + key_details still count as proof
(``proof=vision_fields``): invented names not in those fields are dropped the same way. When
every term is in the fields, status stays ``image_only``.

Also: soft filler phrases are stripped, and a near-title paraphrase is flagged (``title_echo``) but
left as written: padding it with printed ``key_details`` read worse every time (learning/30). A
sentence that loses only list items to the check keeps the rest (``repair_sentence``).

Not every flag is wrong (``fourth`` for ``4TH``): that is why the raw file keeps the original.
"""

import re
from typing import Dict, List, Optional

PLACE = set("level levels floor floors room rooms suite zone phase sector area bulletin addendum unit".split())
COMMON = set(
    "this the it a an these its sheet drawing drawings plan plans shows details includes provides "
    "outlines depicts specifies presents covers indicates and with for of at in on".split()
)
FILL_FIELDS = ("document_number", "title", "site", "building_address", "project_number", "project_name",
               "client", "revision_name", "revision_status", "discipline_printed", "scale")

# Soft inventing / register filler — not a printed fact unless the sheet literally says it.
_FILLER = re.compile(
    r",?\s*covering\s+[\w\s/,&-]*?\band\s+related\s+(?:architectural\s+|electrical\s+|mechanical\s+)?"
    r"(?:work|items|systems|finishes)\b"
    r"|,\s*and\s+related\s+(?:architectural\s+|electrical\s+|mechanical\s+)?"
    r"(?:work|items|systems|finishes)\b"
    r"|\band\s+related\s+(?:architectural\s+|electrical\s+|mechanical\s+)?"
    r"(?:work|items|systems|finishes)(?:\s+for\s+[\w\s/,&-]+?)?(?=[.,]|$)"
    r"|\bfor\s+(?:change\s+rooms\s+and\s+)?associated\s+areas\b"
    r"|\band\s+associated\s+(?:areas|spaces|rooms|works?)\b"
    r"|\bvarious\s+(?:areas|rooms|items|systems)\b"
    r"|\band\s+other\s+(?:related\s+)?(?:work|items|areas)\b",
    re.I,
)

_TITLE_STOP = set(
    "a an the of and for to in on at by with from as is are was were be been being "
    "sheet drawing plan plans detail details layout section elevation elevations "
    "general notes note as built asbuilt".split()
)


def norm(s) -> str:
    return re.sub(r"[^0-9a-z]", "", str(s).lower())


def _tokens(summary: str) -> List[str]:
    """Words, with ``VOIP/data`` split so each side is judged on its own."""
    out: List[str] = []
    for raw in summary.split():
        parts = raw.split("/")
        out.extend(parts[:-1] + [parts[-1]] if len(parts) > 1 and all(parts) else [raw])
    return out


def specific_terms(summary: str) -> List[str]:
    out: List[str] = []
    start, prev = True, ""
    for raw in _tokens(summary):
        w = raw.strip(",.;:()[]\"'“”‘’")
        if w.endswith(("'s", "’s")):
            w = w[:-2]
        is_start, start = start, raw.endswith((".", "!", "?", ":"))
        place, prev = prev, w.lower()
        if not w:
            continue
        has_digit = any(c.isdigit() for c in w)
        letters = [c for c in w if c.isalpha()]
        if w.isdigit() and place in PLACE:
            one = place[:-1] if place.endswith("s") and place[:-1] in PLACE else place  # "Levels 2" -> "level 2"
            out.append(f"{one} {w}")
        elif has_digit:
            if re.fullmatch(r"\d+(st|nd|rd|th)(-[a-z]+)?", w.lower()):
                continue  # "10th-floor" for a sheet that prints "10FL": a paraphrase, not a fact
            if len(norm(w)) >= 2 or letters:
                out.append(w)
        elif len(letters) >= 2 and all(c.isupper() for c in letters):
            out.append(w)
        elif w[0].isupper() and not is_start and w.lower() not in COMMON and w.lower() not in PLACE:
            out.append(w)
    return out


class Hay(str):
    """The normalised evidence (``norm``), with its words for the lower-case claims (``summary_claims``) when there
    is evidence to check them against: a text layer or OCR text."""
    evidence = None


def haystack(text: str, answer: Optional[dict], claims: bool = False) -> str:
    parts = [text or ""]
    a = answer or {}
    parts += [str(a.get(f) or "") for f in FILL_FIELDS]
    parts += [str(x) for x in (a.get("authors") or [])]
    parts += [str(x) for x in (a.get("key_details") or [])]
    joined = " ".join(parts)
    if claims:
        from extract.summary_claims import Evidence
        hay = Hay(_units_norm(joined))
        units = re.sub(r"(\d)\s*(?:\"|”|''|IN\.(?!\w))", r"\1 inch inches ", joined, flags=re.I)
        units = re.sub(r"(\d)\s*(?:'|’)(?!')", r"\1 foot feet ", units)
        hay.evidence = Evidence(units, document_number=a.get("document_number"))
        return hay
    return _units_norm(joined)


def _units_norm(joined: str) -> str:
    # a summary writes a printed 4" as "4-inch" and 17' as "17-foot": both spellings count (SO-20260397 GEN-07457's
    # "4-inch medical vacuum" was dropped beside the key detail 4" MEDICAL VACUUM, 2026-12-08, learning/35)
    units = re.sub(r"(\d)\s*(?:\"|”|''|IN\.(?!\w))", r"\1 inch inches ", joined, flags=re.I)
    units = re.sub(r"(\d)\s*(?:'|’)(?!')", r"\1 foot feet ", units)
    return norm(joined + " " + units)


def unsupported(summary: str, hay: str) -> List[str]:
    bad: List[str] = []
    for t in specific_terms(summary):
        n = norm(t)
        if not n or n in hay or (n.endswith("s") and n[:-1] in hay):
            continue
        bad.append(t)  # "level 9" is checked as the pair: a lone 9 proves nothing
    evidence = getattr(hay, "evidence", None)
    if evidence is not None:  # lower-case claims: a room, a system, the scope (summary_claims)
        from extract.summary_claims import unprinted_claims
        bad += [w for w in unprinted_claims(summary, evidence) if w not in bad]
    return bad


ABBREVIATIONS = {"no.", "nos.", "st.", "dr.", "mr.", "ms.", "inc.", "ltd.", "co.", "approx.", "dwg.", "dwgs.",
                 "e.g.", "i.e.", "vs.", "etc.", "fig.", "ref.", "typ.", "min.", "max.", "ave.", "blvd."}


def sentences(summary: str) -> List[str]:
    """Split after . ! ? and a space, but not after ``No.``, ``Inc.``, a lone initial..."""
    out: List[str] = []
    for piece in re.split(r"(?<=[.!?])\s+", summary.strip()):
        if not piece:
            continue
        prev = out[-1].split()[-1].lower() if out else ""
        if out and (prev in ABBREVIATIONS or re.fullmatch(r"[a-z]\.", prev)):
            out[-1] += " " + piece
        else:
            out.append(piece)
    return out


def strip_filler(summary: Optional[str]) -> Optional[str]:
    """Remove soft filler clauses that are not printed facts."""
    if not summary or not str(summary).strip():
        return None
    out = _FILLER.sub("", str(summary))
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"\s+([,;:.])", r"\1", out)
    out = re.sub(r",[,\s]*\.", ".", out)
    out = out.strip(" ,;")
    if out and out[-1] not in ".!?":
        out += "."
    return out or None


def _content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(w) > 1 and w not in _TITLE_STOP}


def title_echo_ratio(summary: Optional[str], title: Optional[str]) -> float:
    """How much the summary restates the title (1.0 = title echoed with little else).

    High when almost every title content-word appears and a good share of the summary is
    those words (site / “as-built” extras alone do not cancel a title restatement).
    """
    sw, tw = _content_words(summary or ""), _content_words(title or "")
    if not sw or not tw:
        return 0.0
    overlap = len(sw & tw)
    from_title = overlap / len(sw)
    title_cov = overlap / len(tw)
    return max(from_title, title_cov if from_title >= 0.45 else 0.0)


def enrich_title_echo(summary: str, answer: Optional[dict]) -> tuple:
    """``(summary, title_echo, ratio)``: whether the summary mostly restates the title. It is flagged, never
    padded: printed key_details pasted onto it ("including BULLETIN 157;CONSTRUCTION;HWS", "including AS-BUILT",
    a note sentence) read worse than the title echo on every sheet seen (SO-20260396 and the stored sets,
    learning/30)."""
    ratio = title_echo_ratio(summary, (answer or {}).get("title") or "")
    return summary, ratio >= 0.75, ratio


_LIST_LEAD = re.compile(r"^(?:including|showing|with|covering|plus|such as)\s+", re.I)
# an item with one of these carries its own phrase, and the items after it may hang on it, not on the lead:
# "showing piping demolition around the Cyberknife, control rooms, and corridors" (GEN-07292)
_INNER_PREPOSITION = re.compile(r"\b(?:with|for|around|of|in|at|on|from|to|near|between|under|over|through|into|"
                                r"within|along|beside|behind|below|above|serving|serves|served|connecting|feeding|"
                                r"supplying|among|across|via|per|by)\b", re.I)


def repair_sentence(sentence: str, hay: str) -> Optional[str]:
    """``sentence`` without the list items that name something the sheet does not print, or None when its main
    clause does. GEN-07327's one sentence lost everything for "MRI" in one item of "including MRI control-room
    and machine-room interfaces, emergency lighting control, ..." (the sheet prints MR; learning/30)."""
    if not unsupported(sentence, hay):
        return sentence
    end = sentence[-1] if sentence[-1:] in (".", "!", "?") else ""
    parts = (sentence[:-1] if end else sentence).split(", ")
    if len(parts) >= 2 and not parts[-1].startswith("and ") and " and " in parts[-1] and not _LIST_LEAD.match(parts[-1]):
        head, tail = parts[-1].rsplit(" and ", 1)  # "storage and washrooms": the list's last two items
        if not unsupported(head, hay) or not unsupported(tail, hay):
            parts[-1:] = [head, "and " + tail]
    if len(parts) < 3 or unsupported(parts[0], hay):
        return None
    # only a plain list: "<main>, including a, b, ..., and z" with no "with" / "for" inside its items; a comma
    # split of anything else breaks it (BENZ-007727, MEX-03780 on the live 99)
    lead_at = next((i for i, p in enumerate(parts[1:], 1) if _LIST_LEAD.match(p)), None)
    if (lead_at is None or not parts[-1].startswith("and ")
            or any(unsupported(p, hay) for p in parts[1:lead_at])
            or any(_INNER_PREPOSITION.search(_LIST_LEAD.sub("", p)) for p in parts[lead_at:])):
        return None
    kept, lead, dropped_last = [parts[0]], "", False
    for i, part in enumerate(parts[1:], 1):
        if unsupported(part, hay):
            m = _LIST_LEAD.match(part)
            lead = m.group(0) if m else lead
            dropped_last = i == len(parts) - 1
            continue
        if lead and not _LIST_LEAD.match(part):
            part = lead + (part[4:] if part.startswith("and ") else part)
        lead = ""
        kept.append(part)
    if dropped_last and len(kept) > 2 and not kept[-1].startswith("and "):
        kept[-1] = "and " + kept[-1]
    if len(kept) == 2 and kept[1].startswith("and "):
        kept[1] = kept[1][4:]
    out = ", ".join(kept) + end
    # two items left of a list: "storm and laboratory", not "storm, and laboratory"
    if lead_at is not None and len(kept) - lead_at == 2 and kept[-1].startswith("and "):
        out = ", ".join(kept[:-1]) + " " + kept[-1] + end
    return None if unsupported(out, hay) else out


MIN_WORDS = 5  # a kept summary shorter than this says too little: the one from the fields is written instead


def summary_from_fields(fields: Optional[dict], evidence_text: Optional[str] = None) -> Optional[str]:
    """The summary written from the sheet's fields (``summary_claims.fields_summary``); its key details only those
    the sheet's own text (text layer or OCR) prints."""
    from extract.summary_claims import fields_summary
    f = fields or {}
    printed = norm(evidence_text or "")
    details = [d for d in (f.get("key_details") or []) if printed and norm(d) and norm(d) in printed]
    return fields_summary(f.get("title"), f.get("project_name"), f.get("site"),
                          f.get("revision_status") or f.get("revision_name"), details)


def check_summary(summary: Optional[str], text: str, answer: Optional[dict], has_text: bool,
                  ocr_text: Optional[str] = None, fields: Optional[dict] = None) -> Dict[str, object]:
    """``{"status", "unsupported", "kept", "proof", ...}``; ``kept`` is the summary the cleaned file may use.
    ``proof`` says what it was checked against: ``text layer``, ``ocr`` (a scan's Read OCR text, from the
    Buildings pass: SO-20260397 had 267 of 287 scan summaries checked against nothing but the agent's own fields,
    and true details cut) or ``vision_fields`` (a scan with no OCR text)."""
    if not summary or not str(summary).strip():
        return {"status": "empty", "unsupported": [], "kept": None}
    original = str(summary).strip()
    summary = strip_filler(original) or original
    ocr = str(ocr_text or "").strip() if not has_text else ""
    proof = "text layer" if has_text else ("ocr" if ocr else "vision_fields")
    hay = haystack(text if has_text else ocr, answer, claims=proof != "vision_fields")
    fields = {**(answer or {}), **{k: v for k, v in (fields or {}).items() if v}}  # the cleaned values first
    bad = unsupported(summary, hay)
    title_echo = False
    echo_ratio = title_echo_ratio(summary, (answer or {}).get("title"))

    def _finish(status: str, kept: Optional[str], unsupported_terms: List[str], **extra) -> Dict[str, object]:
        nonlocal title_echo, echo_ratio
        if kept:
            kept2, title_echo, echo_ratio = enrich_title_echo(kept, answer)
            # Re-check enrichment against the same haystack (key_details are already in hay).
            if kept2 and unsupported(kept2, hay):
                kept2 = kept  # enrichment introduced something odd — keep pre-enrichment
                title_echo = echo_ratio >= 0.75
            else:
                kept = kept2
        out = {"status": status, "unsupported": unsupported_terms, "kept": kept,
               "title_echo": title_echo, "title_echo_ratio": round(echo_ratio, 3)}
        out.update(extra)
        return out

    if proof == "vision_fields":
        # nothing to check the sentences against (a scan with no OCR text): the summary says what the fields say
        composed = summary_from_fields(fields)
        if composed:
            return {"status": "from_fields", "unsupported": bad, "kept": composed, "proof": "vision_fields",
                    "title_echo": False, "title_echo_ratio": round(echo_ratio, 3)}
        if not bad:
            return _finish("image_only", summary, [], proof="vision_fields")
        keep = [r for r in (repair_sentence(s, hay) for s in sentences(summary)) if r]
        kept = " ".join(keep) or None
        if kept:
            kept = strip_filler(kept) or kept
        return _finish("partly_dropped" if kept else "dropped", kept, bad, proof="vision_fields")

    if not bad:
        return _finish("grounded", summary, [], proof=proof)
    keep = [r for r in (repair_sentence(s, hay) for s in sentences(summary)) if r]
    kept = " ".join(keep) or None
    if kept:
        kept = strip_filler(kept) or kept
    if not kept or len(kept.split()) < MIN_WORDS:  # too little left to read: what the fields say, never empty
        composed = summary_from_fields(fields, text if has_text else ocr)
        if composed:
            return {"status": "from_fields", "unsupported": bad, "kept": composed, "proof": proof,
                    "title_echo": False, "title_echo_ratio": round(echo_ratio, 3)}
    if kept and keep and keep[0] != (repair_sentence(sentences(summary)[0], hay) or ""):
        # the first sentence went ("The scope includes ...", "It includes ..."): the fields' sentence leads
        lead = summary_from_fields({**fields, "key_details": []})
        if lead:
            kept = lead + " " + kept
    return _finish("partly_dropped" if kept else "dropped", kept, bad, proof=proof)
