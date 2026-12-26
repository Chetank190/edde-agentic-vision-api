"""Checks across the sheets of one job, run when the workbooks are written (no Azure; learning/35).

Each sheet is read and cleaned on its own, so the same job can come out several ways. Two fixes use the job's
other sheets, within one folder of the job (a folder holds one set, from one office):

- ``job_folder_majority_number``: on a scan, a project number one or two look-alike characters away from the
  number most sheets of its folder print takes that number, in that spelling. SO-20260397's Honeywell set prints
  JOB NO. 22-1741 on 28 sheets; a hand-lettered "22" was read ``ZZ-1741`` on 5 (by luna, terra and Document
  Intelligence alike). ``VTO 7887`` / ``VT0-7887`` became ``VTO-7887``. Only look-alike characters count:
  ``88028-3`` (another phase) is never ``88028``. Sheets with a text layer keep what they print.
- ``job_same_number_name``: a sheet with a project number and no project name takes the name its folder's other
  sheets with that number print, when at least two of them print one and all agree (letter case, spaces and
  punctuation aside). The name is not printed on that sheet: it is the job's, as Echo files it.

The checks never invent a number or a name: they take one the job's own sheets print, and they need a majority.
"""

import collections
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

from extract.echo_rules import project_cell

# characters a scan read mixes up (upper case): 0/O/D/Q, 1/I/L/7, 2/Z, 5/S/6, 6/G/C/8, 8/B/3/0, 4/A
_PAIRS = [("0", "O"), ("0", "D"), ("0", "Q"), ("O", "D"), ("O", "Q"), ("1", "I"), ("1", "L"), ("I", "L"),
          ("1", "7"), ("2", "Z"), ("5", "S"), ("5", "6"), ("6", "G"), ("6", "C"), ("C", "G"), ("6", "8"),
          ("3", "8"), ("0", "8"), ("8", "B"), ("4", "A")]
CONFUSABLE = frozenset(frozenset(p) for p in _PAIRS)
MAX_DIFFERENT = 2
MIN_MAJORITY = 3  # sheets of the folder printing the majority number
MIN_NAMED = 2  # sheets that print the name a sibling takes


@dataclass
class JobRow:
    """One sheet of the job: where it sits, its cleaned project number and name, whether it is a scan, and the
    raw / cleaned workbook rows the fixes write to."""

    folder: str
    number: Optional[str]
    name: Optional[str]
    scan: bool
    raw: dict
    clean: dict


def number_key(number: Optional[str]) -> str:
    """Letters and digits only, upper case: ``VTO 7887`` = ``VTO-7887``."""
    return re.sub(r"[^0-9A-Z]", "", str(number or "").upper())


def name_key(name: Optional[str]) -> str:
    return " ".join(re.findall(r"[0-9a-z]+", str(name or "").lower()))


def look_alike(a: str, b: str) -> bool:
    """Two number keys of one length that differ only in at most ``MAX_DIFFERENT`` look-alike characters."""
    if len(a) != len(b) or a == b:
        return False
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    return len(diff) <= MAX_DIFFERENT and all(frozenset(p) in CONFUSABLE for p in diff)


def _single(number: Optional[str]) -> bool:
    return bool(number) and not re.search(r"[/;]", str(number))


def _note(row: JobRow, old: str, new: str, rule: str) -> None:
    note = f"Project: {old!r} -> {new!r} ({rule})"
    have = row.raw.get("vision_corrections")
    row.raw["vision_corrections"] = f"{have}; {note}" if have else note


def fix_numbers(rows: List[JobRow]) -> int:
    """``job_folder_majority_number``; returns the number of rows changed."""
    changed = 0
    by_folder: Dict[str, List[JobRow]] = collections.defaultdict(list)
    for r in rows:
        if _single(r.number):
            by_folder[r.folder].append(r)
    for members in by_folder.values():
        keys = collections.Counter(number_key(r.number) for r in members)
        (major, count), = keys.most_common(1)
        if count < MIN_MAJORITY or list(keys.values()).count(count) > 1:
            continue
        spellings = collections.Counter(r.number for r in members if number_key(r.number) == major)
        best, best_n = spellings.most_common(1)[0]
        for r in members:
            if not r.scan or r.number == best:
                continue
            k = number_key(r.number)
            same_key = k == major and best_n >= 2 * spellings[r.number]
            if same_key or (look_alike(k, major) and count >= 2 * keys[k]):
                r.number = best
                changed += 1
                r.raw.setdefault("_job_rules", []).append("job_folder_majority_number")
    return changed


def fill_names(rows: List[JobRow]) -> int:
    """``job_same_number_name``; returns the number of rows changed."""
    changed = 0
    groups: Dict[tuple, List[JobRow]] = collections.defaultdict(list)
    for r in rows:
        if _single(r.number):
            groups[(r.folder, number_key(r.number))].append(r)
    for members in groups.values():
        named = [r for r in members if name_key(r.name)]
        if len(named) < MIN_NAMED or len({name_key(r.name) for r in named}) != 1:
            continue
        best = collections.Counter(r.name for r in named).most_common(1)[0][0]
        for r in members:
            if not name_key(r.name):
                r.name = best
                changed += 1
                r.raw.setdefault("_job_rules", []).append("job_same_number_name")
    return changed


def _words(name: Optional[str]) -> List[str]:
    return name_key(name).split()


def full_names(rows: List[JobRow]) -> int:
    """``job_full_name``: within one folder and project number, a name that is a longer name of that number without
    its first (or last) words takes the longer name, when 2+ sheets have the longer one and the words it lacks are a
    name some sheet of the job gives as its whole project name (the hospital). SO-20260397's project block prints
    OTTAWA GENERAL HOSPITAL / 501 SMYTH RD. / CHASSIS ADDITION AND RENOVATION: 7 reads gave the whole name, 8 the
    work line alone; Echo files one name per project number (89 % of 19,509) and names toh's 91035 "Ottawa General
    Hospital Renovations" (2026-12-08, learning/35). ``88028`` with NORTH EXPANSION vs NORTH EXPANSION PHASE 2 does
    not merge: PHASE 2 is no project name of the job."""
    changed = 0
    whole = {name_key(r.name) for r in rows if name_key(r.name)}
    groups: Dict[tuple, List[JobRow]] = collections.defaultdict(list)
    for r in rows:
        if _single(r.number) and name_key(r.name):
            groups[(r.folder, number_key(r.number))].append(r)
    for members in groups.values():
        counts = collections.Counter(name_key(r.name) for r in members)
        longest = sorted((k for k, n in counts.items() if n >= MIN_NAMED), key=lambda k: (-len(k.split()), -counts[k]))
        if not longest:
            continue
        top = longest[0].split()
        best = collections.Counter(r.name for r in members if name_key(r.name) == longest[0]).most_common(1)[0][0]
        for r in members:
            w = _words(r.name)
            if not w or len(w) >= len(top):
                continue
            extra = top[:len(top) - len(w)] if top[len(top) - len(w):] == w else (
                top[len(w):] if top[:len(w)] == w else None)
            if extra and " ".join(extra) in whole:
                r.name = best
                changed += 1
                r.raw.setdefault("_job_rules", []).append("job_full_name")
    return changed


def same_spelling(rows: List[JobRow], known: Iterable[str] = ()) -> int:
    """``job_name_spelling``: within one folder and project number (none included), names that are the same words
    (letter case, punctuation aside) take the spelling most of those sheets have; a tie takes the org's project-list
    spelling when exactly one of them is that. SO-20260397 had ``None Assigned - Ottawa General Hospital`` and
    ``... - OTTAWA GENERAL HOSPITAL`` on 19 sheets each: two Project cells for one project."""
    changed = 0
    known_by_key: Dict[str, set] = collections.defaultdict(set)
    for k in known or ():
        if k:
            known_by_key[name_key(k)].add(str(k))
    groups: Dict[tuple, List[JobRow]] = collections.defaultdict(list)
    for r in rows:
        if name_key(r.name) and (not r.number or _single(r.number)):
            groups[(r.folder, number_key(r.number), name_key(r.name))].append(r)
    for (_f, _n, k), members in groups.items():
        spellings = collections.Counter(r.name for r in members).most_common()
        if len(spellings) < 2:
            continue
        if spellings[0][1] > spellings[1][1]:
            best = spellings[0][0]
        else:
            tied = [s for s, n in spellings if n == spellings[0][1] and s in known_by_key.get(k, ())]
            if len(tied) != 1:
                continue
            best = tied[0]
        for r in members:
            if r.name != best:
                r.name = best
                changed += 1
                r.raw.setdefault("_job_rules", []).append("job_name_spelling")
    return changed


def author_core(name: str) -> str:
    """An author's words, upper case, ``&`` / ``+`` as AND, no punctuation: letter case and punctuation aside."""
    s = str(name or "").upper().replace("&", " AND ").replace("+", " AND ")
    return " ".join(re.sub(r"[^A-Z0-9 ]", " ", s).split())


def author_spellings(rows: List[JobRow]) -> int:
    """``job_author_spelling``: within one folder, an author written in another letter case or punctuation than most
    of the folder's sheets write it takes that spelling (``Canadian International Comstock Company Limited`` on 2
    sheets, upper case on 13). Letters never change: the most-read spelling of a logo is no proof (SO-20260397 prints
    ``Chorley & Bisset Ltd.``; 6 of 10 reads wrote ``Bissett``). Returns the number of rows changed."""
    changed = 0
    by_folder: Dict[str, List[JobRow]] = collections.defaultdict(list)
    for r in rows:
        by_folder[r.folder].append(r)
    for members in by_folder.values():
        counts: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for r in members:
            for a in _authors(r.clean.get("Authors")):
                counts[author_core(a)][a] += 1
        best = {}
        for core, spellings in counts.items():
            top = spellings.most_common(2)
            if len(top) == 2 and top[0][1] > top[1][1] and top[0][1] >= MIN_NAMED:
                best[core] = top[0][0]
        if not best:
            continue
        for r in members:
            names = _authors(r.clean.get("Authors"))
            new = list(dict.fromkeys(best.get(author_core(a), a) for a in names))
            if new != names:
                note = f"Authors: {r.clean.get('Authors')!r} -> {';'.join(new)!r} (job_author_spelling)"
                have = r.raw.get("vision_corrections")
                r.raw["vision_corrections"] = f"{have}; {note}" if have else note
                r.clean["Authors"] = ";".join(new)
                changed += 1
    return changed


def author_support(rows: List[JobRow]) -> int:
    """``job_author_support``: a firm kept as read from the image beside an org author (raw ``vision_authors_unverified``,
    ``extract.clean.printed_and_org_authors``) stays only when another sheet of its folder lists the same firm
    (``likely_same_firm``). SO-20260397: APV Canada Inc. on 32 sheets, G. Granek & Assoc. on 26 stay; the B+H logo
    written out as "Breuer + Hansen Architect" or "Begley Hannan Architects" on one sheet each goes. Returns the number
    of rows changed."""
    from extract.clean import likely_same_firm

    changed = 0
    by_folder: Dict[str, List[JobRow]] = collections.defaultdict(list)
    for r in rows:
        by_folder[r.folder].append(r)
    for members in by_folder.values():
        listed = [(id(r), a) for r in members for a in _authors(r.clean.get("Authors"))]
        for r in members:
            doubtful = [u.strip() for u in str(r.raw.get("vision_authors_unverified") or "").split(";") if u.strip()]
            if not doubtful:
                continue
            gone = [u for u in doubtful if not any(rid != id(r) and likely_same_firm(u, a) for rid, a in listed)]
            if not gone:
                continue
            names = _authors(r.clean.get("Authors"))
            new = [a for a in names if a not in gone]
            note = f"Authors: {';'.join(gone)!r} dropped (job_author_support: no other sheet shows the firm)"
            have = r.raw.get("vision_corrections")
            r.raw["vision_corrections"] = f"{have}; {note}" if have else note
            r.clean["Authors"] = ";".join(new) or "None Assigned"
            if "Authors" in r.raw:
                r.raw["Authors"] = r.clean["Authors"]
            changed += 1
    return changed


def _cased(word: str, like: str) -> str:
    return word.upper() if like.isupper() else word.title() if like.istitle() else word.lower()


def author_words(rows: List[JobRow]) -> int:
    """``job_author_words``: in the firms kept as read from the image (``vision_authors_unverified``), a word of five
    letters or more one typo from a word those names of its folder have on 3+ sheets, at least twice as many, takes
    that word; the rest of the name stays as read (SO-20260397's APV sheets print "Tristan Construction Ltd." on some,
    "Tristan Construction." on others: "Tristant" and "Triston" were misreads, the "Ltd." is the sheet's own). Org
    authors and sheets without one are not touched (GEN-07432's Chorley & Bisset). Returns the number of rows
    changed."""
    from extract.clean import one_edit_apart

    changed = 0
    by_folder: Dict[str, List[JobRow]] = collections.defaultdict(list)
    for r in rows:
        by_folder[r.folder].append(r)
    for members in by_folder.values():
        kept = {id(r): [u.strip() for u in str(r.raw.get("vision_authors_unverified") or "").split(";")
                        if u.strip() and u.strip() in _authors(r.clean.get("Authors"))] for r in members}
        counts: collections.Counter = collections.Counter()
        for r in members:
            counts.update({w.upper() for u in kept[id(r)] for w in re.findall(r"[A-Za-z]+", u) if len(w) >= 5})
        fix = {}
        for w, n in counts.items():
            better = [v for v, m in counts.items() if v != w and m >= MIN_MAJORITY and m >= 2 * n
                      and one_edit_apart(w, v)]
            if len(better) == 1:
                fix[w] = better[0]
        if not fix:
            continue
        for r in members:
            names = _authors(r.clean.get("Authors"))
            new = [re.sub(r"[A-Za-z]+", lambda m: _cased(fix[m.group(0).upper()], m.group(0))
                          if m.group(0).upper() in fix else m.group(0), a) if a in kept[id(r)] else a for a in names]
            if new != names:
                note = f"Authors: {r.clean.get('Authors')!r} -> {';'.join(new)!r} (job_author_words)"
                have = r.raw.get("vision_corrections")
                r.raw["vision_corrections"] = f"{have}; {note}" if have else note
                r.clean["Authors"] = ";".join(new)
                if "Authors" in r.raw:
                    r.raw["Authors"] = r.clean["Authors"]
                changed += 1
    return changed


def org_project_names(orgs) -> List[str]:
    """The project names of the orgs' contexts (``extract.clean.OrgContext``), for ``apply``'s spelling tie."""
    out = []
    for o in (orgs or {}).values():
        for p in getattr(getattr(o, "ctx", None), "projects", None) or []:
            name = p.get("name") if isinstance(p, dict) else None
            if name:
                out.append(str(name))
    return out


def _authors(cell) -> List[str]:
    return [a.strip() for a in str(cell or "").split(";") if a.strip() and a.strip() != "None Assigned"]


def _head(document: str) -> str:
    """A Document #'s key without its last number: ``OE-1741 SHT. 12`` -> ``OE1741SHT``."""
    return re.sub(r"\d+$", "", number_key(document))


def document_heads(rows: List[JobRow]) -> int:
    """``job_folder_majority_drawing_number``: on a scan, a Document # whose part before the sheet's own number is one or
    two look-alike characters from the part 3+ sheets of its folder share (at least twice as many) takes those
    characters, the rest of what was read kept. SO-20260397's Honeywell set prints OE-1741 SHT. n by hand on 34
    sheets; the hand-lettered O was read D on 5 (``DE-1741 SHT 23``). Text PDFs keep what they print."""
    changed = 0
    by_folder: Dict[str, List[JobRow]] = collections.defaultdict(list)
    for r in rows:
        doc = str(r.clean.get("Document #") or "")
        if doc and doc != "None Assigned" and len(_head(doc)) >= 3:
            by_folder[r.folder].append(r)
    for members in by_folder.values():
        heads = collections.Counter(_head(r.clean["Document #"]) for r in members)
        (major, count), = heads.most_common(1)
        if count < MIN_MAJORITY or list(heads.values()).count(count) > 1:
            continue
        for r in members:
            doc = r.clean["Document #"]
            h = _head(doc)
            if not r.scan or h == major or not look_alike(h, major) or count < 2 * heads[h]:
                continue
            out, i = [], 0
            for ch in doc:
                if ch.isalnum() and i < len(major):
                    out.append(major[i] if ch.upper() != major[i] else ch)
                    i += 1
                else:
                    out.append(ch)
            new = "".join(out)
            note = f"Document #: {doc!r} -> {new!r} (job_folder_majority_drawing_number)"
            have = r.raw.get("vision_corrections")
            r.raw["vision_corrections"] = f"{have}; {note}" if have else note
            r.clean["Document #"] = new
            if "Document #" in r.raw:
                r.raw["Document #"] = new
            changed += 1
    return changed


def apply(rows: Iterable[JobRow], known_names: Iterable[str] = ()) -> Dict[str, int]:
    """The fixes over one job's rows, in place: the cleaned ``Project`` cell of a changed row is written again and
    the change noted in the raw row's ``vision_corrections``. ``known_names``: the org's project names (a spelling
    tie). Returns the counts per rule."""
    rows = list(rows)
    before = {id(r): (r.number, r.name, r.clean.get("Project")) for r in rows}
    counts = {"job_folder_majority_number": fix_numbers(rows), "job_same_number_name": fill_names(rows)}
    counts["job_full_name"] = full_names(rows)
    counts["job_name_spelling"] = same_spelling(rows, known_names)
    counts["job_author_support"] = author_support(rows)
    counts["job_author_words"] = author_words(rows)
    counts["job_author_spelling"] = author_spellings(rows)
    counts["job_folder_majority_drawing_number"] = document_heads(rows)
    for r in rows:
        rules = r.raw.pop("_job_rules", None)
        if not rules:
            continue
        old_cell = before[id(r)][2]
        r.clean["Project"] = project_cell(r.number, r.name)
        _note(r, str(old_cell), r.clean["Project"], ", ".join(dict.fromkeys(rules)))
    return counts
