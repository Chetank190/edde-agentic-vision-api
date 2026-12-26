"""What a summary may claim, and a summary written from the sheet's own fields (learning/44).

``summary_check`` drops a sentence whose capitalised name, code or number the sheet does not print. Lower-case
words went unchecked, and the model wrote things the sheet never says: "patient bays" where it prints BAY,
"structural sections ... brace loads", "clinical areas" on a fire plan (2026-12-21 review: 187 of 601 summaries
with a text layer or OCR text used such a word). Here:

* ``unprinted_claims``: the lower-case words of a summary that make a claim (a room, a system, a trade, the
  scope) and that the evidence does not print, in any form (removal / REMOVE, washrooms / WASHROOM), as a
  standard drawing abbreviation (WR for washroom, ELEC for electrical) or as the sheet number's discipline
  letter (E-201: electrical). Words that only describe the drawing (plan, layout, showing, connections,
  routing...) are not claims (``REGISTER``): the labelled review of 2026-12-22 sorted the 268 unprinted words
  of the four SO jobs' summaries into these two kinds.
* ``fields_summary``: a summary from the fields read off the sheet (its title, project, site, as-built status,
  and printed key details when they were checked), for a sheet whose summary can not be checked (a scan with
  no OCR text) or kept nothing worth reading after the check. It says nothing the other columns do not.
"""
import re
from typing import Iterable, List, Optional, Sequence, Set

# descriptive words: how a drawing is described, not what it claims to hold
# 2026-12-22 (the summary audit, learning/45): southeast / northeast / northwest / southwest, perimeter, proposed,
# complex, upper and lower are claims now, checked like any word: GEN-07520's "southeast tower perimeter" and
# GEN-07591's "hospital complex" stood here unchecked; over 564 kept summaries they were printed every other time
REGISTER = set("""
plan plans support supports supporting spaces space serving serves serve work works coordination related connections
connection arrangement arrangements associated conditions identifies identified identifying identification details detail
detailed requirements layouts layout address addresses addressed systems system documents documentation scope information
through provisions services service references reference referenced components component around routing circulation
schedules schedule portion portions views view adjacent first second third fourth fifth elements element dimensional
diagram diagrams specify latest two three four five six units unit register marked members member main lines line table
tables presents present depicts depict process annotations annotation partial dimensions dimension numbers number symbols
symbol labeled labelled base multiple runs run among internal representative largely illegible project projects repeated
adjoining direct contains contain notation concludes locations location connected material materials alongside
coverage elevation elevations section sections schematic schematics drawn records record recorded guidance delivering non
feeds feed items item types type overall full complete typical various several key keyed legend legends indicated
indicates indicating noted listed cover covers equipment devices device building buildings surrounding facilities facility
installation installations update updated updates revision revisions revised issued issue information page pages
title titles index set sets part parts large small left right north south east west centre center side sides end ends top bottom front rear plus selected relevant specific overview summary
data drawing's sheet's enlarged reflected product products perspective perspectives isometric axonometric rendering renderings""".split())

# stop words and the words every summary uses
STOP = set("""
a an the and or of for to in on at by with from as is are be been this that these those its it into onto per via also both
each all any other their which who where when while within without between under over above below near along across about
sheet sheets drawing drawings shows show showing shown includes including include included covering covered provides providing
lists listing list notes note general level levels floor floors area areas room rooms new existing has have will can than
there here only one""".split())

# standard drawing abbreviations: a word is printed when one of its abbreviations is
ABBREVIATIONS = {
    "washroom": ["wr", "w/r", "wash"], "electrical": ["elec", "elect"], "mechanical": ["mech"], "laboratory": ["lab", "labs"],
    "examination": ["exam"], "storage": ["stor", "strg", "stg"], "corridor": ["corr", "cor"], "air": ["ahu", "a/c", "hvac"],
    "handling": ["ahu"], "conditioning": ["a/c", "hvac"], "plumbing": ["plumb", "plbg", "plg"], "conference": ["conf"],
    "reception": ["recep"], "demolition": ["demo"], "heating": ["htg", "hvac"], "ventilation": ["vent", "hvac"],
    "telephone": ["tel", "tele"], "communication": ["comm", "comms"], "generator": ["gen"], "transformer": ["xfmr"],
    "receptacle": ["recept", "recpt"], "diffuser": ["diff"], "damper": ["dmpr"], "maintenance": ["maint"],
    "administration": ["admin"], "department": ["dept"], "emergency": ["emerg"], "elevator": ["elev"], "janitor": ["jan"],
    "office": ["off"], "patient": ["pt"], "fire": ["fa", "f/a", "fhc", "frr"], "alarm": ["fa", "f/a"],
    "sprinkler": ["spr", "spkr"], "existing": ["ex", "exist", "existg", "exst"], "architectural": ["arch"],
    "structural": ["struct"], "medical": ["med"], "chilled": ["chw", "chws", "chwr"], "domestic": ["dcw", "dhw"],
    "cold": ["dcw"], "hot": ["dhw"], "power": ["pwr"], "lighting": ["ltg"], "control": ["ctrl"], "smoke": ["smk"],
    "temperature": ["temp"], "mechanical room": ["mer"], "column": ["col", "cols"]}

# the sheet number's discipline letter (A-101, E-201, FP-1)
DISCIPLINE_LETTER = {"a": ["architectural"], "s": ["structural"], "m": ["mechanical"], "e": ["electrical"],
                     "p": ["plumbing"], "fp": ["fire", "protection"], "c": ["civil"], "l": ["landscape"], "i": ["interior"]}


def forms(word: str) -> Set[str]:
    """``word`` and its plain inflections (offices -> office, bodies -> body, routing -> route)."""
    w = word.lower()
    out = {w}
    if w.endswith("ies"):
        out.add(w[:-3] + "y")
    if w.endswith("es"):
        out |= {w[:-2], w[:-1]}
    if w.endswith("s"):
        out.add(w[:-1])
    if w.endswith("ing"):
        out |= {w[:-3], w[:-3] + "e"}
    if w.endswith("ed"):
        out |= {w[:-2], w[:-1]}
    return out


VOWELS = set("aeiou")
TYPO_MIN = 8  # letters: a shorter word one letter off is too often another word (sealed / sealer, lever / liver)


def typo_of(word: str, printed: str) -> bool:
    """Whether ``printed`` is ``word`` with one common typo: a doubled letter dropped or added (COMMISIONERS), one
    vowel for another (SEPERATE), a vowel added or dropped (INTEREFERENCES). EXITING is not EXISTING (a consonant
    dropped), PLANNING not PLANTING (a consonant for a consonant)."""
    if word == printed or min(len(word), len(printed)) < TYPO_MIN:
        return False
    if len(word) == len(printed):
        diff = [i for i, (a, b) in enumerate(zip(word, printed)) if a != b]
        return len(diff) == 1 and word[diff[0]] in VOWELS and printed[diff[0]] in VOWELS
    if abs(len(word) - len(printed)) != 1:
        return False
    long, short = (word, printed) if len(word) > len(printed) else (printed, word)
    for i, ch in enumerate(long):
        if long[:i] + long[i + 1:] == short:
            doubled = (i > 0 and long[i - 1] == ch) or (i + 1 < len(long) and long[i + 1] == ch)
            if ch in VOWELS or doubled:
                return True
    return False


class Evidence:
    """The words a summary may claim from: the evidence text and the row's fields."""

    def __init__(self, text: str, fields: Iterable[str] = (), document_number: Optional[str] = None):
        joined = " ".join([text or ""] + [str(f) for f in fields if f]).lower()
        self.tokens: Set[str] = set(re.findall(r"[a-z0-9/]+", joined)) | set(re.findall(r"[a-z]+", joined))
        self.forms: Set[str] = set(self.tokens)
        for t in list(self.tokens):
            self.forms |= forms(t)
        self.stems = {}  # first 5 letters -> words, for removal / REMOVE, modifications / MODIFY
        for t in self.forms:
            if len(t) >= 5 and t.isalpha():
                self.stems.setdefault(t[:5], set()).add(t)
        m = re.match(r"\s*([a-z]{1,2})[\s\-.]?\d", str(document_number or "").lower())
        self.disciplines = set(DISCIPLINE_LETTER.get(m.group(1), [])) if m else set()

    def prints(self, word: str) -> bool:
        w = word.lower()
        fs = forms(w)
        if fs & self.forms or w in self.disciplines or fs & self.disciplines:
            return True
        if any(a in self.tokens for f in fs for a in ABBREVIATIONS.get(f, [])):
            return True
        # the same word in another form: a shared stem of all but its last 2 letters, 5 at least
        for f in fs:
            for t in self.stems.get(f[:5], ()):
                k = 0
                while k < min(len(f), len(t)) and f[k] == t[k]:
                    k += 1
                if k >= max(5, min(len(f), len(t)) - 2):
                    return True
        # the sheet's typo: of 179 words cut on 4 jobs (2026-12-22), 3 were the sheet's misspelling of the word
        # (learning/45); the summary keeps the right spelling
        if len(w) >= TYPO_MIN:
            return any(typo_of(w, t) for t in self._typo_candidates(w))
        return False

    def _typo_candidates(self, w: str):
        """Printed words of ``w``'s length, give or take one, starting with its first two letters."""
        if not hasattr(self, "_by_head"):
            self._by_head = {}
            for t in self.tokens:
                if len(t) >= TYPO_MIN - 1 and t.isalpha():
                    self._by_head.setdefault(t[:2], set()).add(t)
        return [t for t in self._by_head.get(w[:2], ()) if abs(len(t) - len(w)) <= 1]


def unprinted_claims(text: str, evidence: Evidence) -> List[str]:
    """The lower-case words of ``text`` that claim something ``evidence`` does not print."""
    out: List[str] = []
    # lower-case words, and the first word of each sentence ("Electrical details for ...": a claim too)
    first = [m.group(1).lower() for m in re.finditer(r"(?:^|[.!?]\s+)([A-Z][a-z][a-z\-']+)\b", text)]
    for word in dict.fromkeys(first + re.findall(r"\b[a-z][a-z\-']{2,}\b", text)):
        for part in word.strip("'").split("-"):
            if len(part) < 3 or part in STOP or part in REGISTER or part.endswith("'s"):
                continue
            if not evidence.prints(part):
                out.append(part)
    return out


# words a title prints in capitals that read as plain words in a sentence
PLAIN_WORDS = set("""
plan plans layout layouts partial level floor basement roof ground power systems system lighting electrical mechanical
plumbing architectural structural demolition new existing proposed details detail section sections elevation elevations
schedule schedules legend legends notes note general drawing drawings list key site ceiling reflected fire separation alarm
protection sprinkler sprinklers door doors frame frames finish finishes window windows wall walls room rooms area areas wing and
of for the to with at in on as by from interior exterior enlarged typical diagram diagrams riser risers single line water
supply return chilled hot cold domestic sanitary storm drainage medical gas gases equipment furniture millwork casework
travel distance phasing slab edge framing renovation renovations addition expansion upgrade replacement cover sheet title
index specifications abbreviations symbols fixtures fixture lab laboratory office offices storage washroom washrooms corridor
heating ventilation cooling piping ductwork duct ducts controls control panel panels schedule distribution east west north
south upper lower main first second third fourth fifth sixth seventh eighth ninth tenth part phase stair stairs elevator
elevators layout hardware entrance lobby exit exits hoarding plans elevation keyplan keynotes keynote air car station anchoring line steam aux no nos""".split())


_DOTTED = re.compile(r"(?:[A-Za-z]\.){2,}[A-Za-z]?\.?")
# short words that read as words in a name, not codes (40 BED UNITS, NEW WING)
_SHORT_WORDS = set("bed beds new old bay way end top low main unit wing area room east west hall site park lab care st".split())


def _caps(text: str) -> bool:
    """Printed in capitals: most of its letters are ("OTTAWA HOSPITAL 7th FLOOR 40 BED UNITS")."""
    letters = re.sub(r"[^A-Za-z]", "", text or "")
    return bool(letters) and sum(c.isupper() for c in letters) >= 0.8 * len(letters)


def _acronym(core: str) -> bool:
    """A short code read as letters (HVAC, HPHA, LHSC, MRI, VH), not a short word (FLOW, WING, AREA)."""
    c = core.upper()
    if len(c) <= 2 or not re.search(r"[AEIOUY]", c):
        return True
    return len(c) <= 4 and bool(re.match(r"[^AEIOUY]{3}", c))


def plain_case(text: str, names: Iterable[str] = ()) -> str:
    """A title printed in capitals, as words in a sentence: words in lower case but codes (HVAC, MRI, AHU-1,
    W2-334) and the words of ``names`` (the project's, the site's): "AHU-1 & EF-2 AIR FLOW SCHEMATIC" ->
    "AHU-1 & EF-2 air flow schematic". Text not in capitals stays as it is."""
    if not text or not _caps(text):
        return (text or "").strip()
    out = []
    for tok in re.split(r"(\s+)", text.strip()):
        core = re.sub(r"[^A-Za-z]", "", tok)
        if not core or re.search(r"\d", tok) or tok.isspace() or _DOTTED.fullmatch(tok.strip(",;:()")):
            out.append(tok)  # codes and dotted acronyms (H.V.A.C)
        elif core.lower() not in PLAIN_WORDS and _acronym(core):
            out.append(tok)
        else:
            out.append(tok.lower())
    result = "".join(out)
    for name in names:  # a name the title prints whole keeps its capitals ("... / Ottawa General Hospital")
        n = name_case(name)
        if n and len(n) > 3:
            result = re.sub(re.escape(n), n, result, flags=re.I)
    return result


SMALL_WORDS = set("of and the for at in on to by with de du la le a an".split())


ROOMS_LISTED = 6


def room_sentence(names: Sequence[str], summary: Optional[str]) -> str:
    """A sentence naming the rooms a sheet's tags print (``model3d.rooms.printed_room_names``): every one when
    there are ``ROOMS_LISTED`` or fewer, else the first that many as "including". "" with fewer than 2, or when
    the summary names 2 of them already. Printed names, so nothing in it needs checking."""
    if len(names) < 2:
        return ""
    low = (summary or "").lower()
    if sum(1 for n in names if n.lower() in low) >= 2:
        return ""
    # a single letter stays a capital (STAIR A, not "Stair a": name_case reads a lone A as the article)
    shown = [re.sub(r"(?<= )([a-z])$", lambda m: m.group(1).upper(), name_case(n)) for n in names[:ROOMS_LISTED]]
    listed = ", ".join(shown[:-1]) + " and " + shown[-1]
    return f"It names rooms including {listed}." if len(names) > ROOMS_LISTED else f"It names the rooms {listed}."


def name_case(text: Optional[str]) -> str:
    """A name printed in capitals (a project, a site) as a name: "OTTAWA GENERAL HOSPITAL NORTH EXP. 490" ->
    "Ottawa General Hospital North Exp. 490"; short codes kept (TOH, LHSC, VH, CP 552). Text not in capitals
    stays as it is."""
    t = (text or "").strip().rstrip(" .;:,")
    if not t or not _caps(t):
        return t
    out = []
    for i, tok in enumerate(re.split(r"(\s+)", t)):
        core = re.sub(r"[^A-Za-z]", "", tok)
        if not core or tok.isspace() or re.search(r"\d", tok):
            out.append(tok)
        elif core.lower() in SMALL_WORDS and i:
            out.append(tok.lower())
        elif core.lower() not in _SHORT_WORDS and (len(core) <= 3 or _acronym(core)):
            out.append(tok)  # TOH, LHSC, HPHA, VH
        else:
            out.append(tok[:1] + tok[1:].lower())
    return "".join(out)


_KIND = re.compile(r"\b(plans?|layouts?|details?|sections?|elevations?|schedules?|diagrams?|legends?|notes|lists?|"
                   r"drawings?|index|specifications?|risers?|sheet|perspective|rendering|survey|schematics?)\b", re.I)
# a firm's name is who drew or supplied it, not what the sheet shows (GEN-07548 listed "Honeywell Limited")
_FIRM = re.compile(r"\b(?:LIMITED|LTD|INC|CORP|CORPORATION|ENGINEERS?|ENGINEERING|ARCHITECTS?|CONSULTANTS?|ASSOCIATES|"
                   r"COMPANY|GROUP)\b\.?", re.I)
# a revision or issue stamp is the sheet's history, not what it shows
_STAMP = re.compile(r"\bISSUED\b|\bAS[\s\-]?BUIL[DT]|\bRECORD\b|\bREVISION|\bFOR\s+(?:CONSTRUCTION|TENDER|PERMIT|REVIEW|"
                    r"APPROVAL|INFORMATION)\b|\bDEFICIENC|\bFUTURE\b|\bNOT\s+FOR\b", re.I)
_AS_BUILT = re.compile(r"\bAS[\s\-]?BUILT|\bRECORD\b", re.I)


def _heading(item: str) -> bool:
    """A key detail that reads as a heading (ELECTRICAL LEGEND, GENERAL DRAWING NOTES), not a dimension, a view
    mark or a note's sentence (OCR gives "detail A N.T.S", "Concrete BASE & Hoistway: 17'-0 inches")."""
    t = str(item).strip()
    letters = re.sub(r"[^A-Za-z]", "", t)
    words = re.findall(r"[A-Za-z]{2,}", t)
    return (2 <= len(words) <= 6 and len(t) <= 40 and len(letters) >= 0.75 * len(re.sub(r"\s", "", t))
            and not re.search(r"[\"']|\bN\.?T\.?S\b|\d", t) and not _STAMP.search(t)
            and not re.search(r"\b(?:we|will|shall|be|is|are|must|should|please|to)\b", t, re.I) and not t.endswith(".")
            and not _FIRM.search(t))


def fields_summary(title: Optional[str], project: Optional[str] = None, site: Optional[str] = None,
                   status: Optional[str] = None, details: Iterable[str] = ()) -> Optional[str]:
    """One or two plain sentences from fields read off the sheet; None when there is no title, project or site.
    "Partial level 4 lighting layout for the Pharmacy & Chemotherapy project at Stratford General Hospital,
    marked as-built. It lists the electrical legend and general drawing notes." """
    title = plain_case(title, (project, site)).rstrip(" .;:,") if title else ""
    project, site = (re.sub(r"^the\s+", "", name_case(n), flags=re.I) for n in (project, site))  # "for the THE ..."
    if not (title or project or site):
        return None
    if not title:
        head = "Drawing"
    elif _KIND.search(title):
        head = title
    else:  # a title that names no kind of drawing ("AUX. CAR STATION, ELE. NO: 1 & 2")
        head = "Drawing of " + (title[:1].lower() + title[1:] if not _acronym(re.sub(r"[^A-Za-z]", "", title.split()[0]) or "x") else title)
    low = head.lower()
    if project and project.lower() not in low:
        head += f" for the {project}" + ("" if re.search(r"\bproject\b", project, re.I) else " project")
        low = head.lower()
    if site and site.lower() not in low:
        head += f" at {site}"
    if status and _AS_BUILT.search(status) and "as-built" not in head.lower() and "as built" not in head.lower():
        head += ", marked as-built"
    out = head[:1].upper() + head[1:] + "."
    items = [plain_case(d, (project, site)).rstrip(" .;:,") for d in details if d and _heading(d)]
    items = [i for i in dict.fromkeys(items) if i.lower() not in low][:3]
    if items:
        joined = items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
        out += f" It lists the {joined}."
    return out
