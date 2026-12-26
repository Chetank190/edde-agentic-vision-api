"""
Read a drawing's key plan straight out of the PDF's vector geometry.

A key plan is the small location diagram most sheet sets carry near the title
block: the whole building drawn in outline, divided into named cells, with the
area this sheet covers **shaded**. On the Mercedes-Benz Stadium set it is an
octagon of sixteen cells (A1-A3, AF, B1-B3, BF, C1-C3, CF, D1-D3, DF) and the
sheet's own quadrant is hatched.

The reason this needs its own module -- and cannot be done with text or OCR --
is that **the key plan prints every cell name**. A row's OCR therefore contains
`D3` and `C1` and `B2` alike, with nothing to say which one applies. That is
encoded only in the shading. Any text-only method, an LLM included, is choosing
between sixteen equally-present strings.

In a vector PDF the shading is not pixels, it is drawing operators, so the
answer is exact rather than inferred. On BENZ-004363 the two hatched cells score
23 and 20 stroke-midpoints while the other fourteen score **zero** -- there is
no threshold to tune between those.

Scope, stated plainly:

* **Vector PDFs only.** A scanned sheet has no geometry to read and this
  abstains. Roughly 61% of a 500-drawing sample was vector.
* **Quadrant, not level.** The key plan says `D3`; it does not say which floor.
  `D3` exists under four different levels in the `mbs` taxonomy. Resolving the
  level is the caller's job, from the row's text.
* Nothing here raises. Every failure returns None and the caller carries on.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

# A cell name is short and alphanumeric: "A1", "DF", "C12". Anything longer is
# a room name or a note, not a grid cell.
_CELL_SHAPE = re.compile(r"^[A-Z]{1,2}[0-9]{0,2}$")
MAX_CELL_CHARS = 3

# How far apart two labels may sit and still count as the same diagram, in PDF
# points. A key plan is a few inches across; 320pt is generous at any sheet
# size while still separating it from the drawing's own border grid.
CLUSTER_SPAN = 320.0

# Half-width of the probe box centred on a cell's label, in points. The label
# sits inside its cell, so a small box samples that cell's fill without
# reaching into its neighbours.
PROBE_HALF = 12.0

# Stroke-midpoints inside the probe box before a cell counts as shaded.
# Measured separation on the MBS set is 20-23 for shaded against 0 for the
# rest, so this sits in an empty gap rather than on a slope.
HATCH_MIN_STROKES = 5

# A key plan worth trusting names most of the building. Below this the cluster
# is more likely a schedule or a border grid that happens to use short codes.
MIN_CLUSTER_CELLS = 8

# Refuse a diagram where nearly everything is "shaded" -- that is a fill
# pattern or a dense detail, not a location key.
MAX_ACTIVE_SHARE = 0.6


@dataclass(frozen=True)
class KeyPlanResult:
    """What one page's key plan says. ``active`` is the answer."""

    active: Tuple[str, ...]
    cells: Tuple[str, ...]
    scores: dict = field(default_factory=dict)
    page: int = 0
    source_path: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.active)

    @property
    def margin(self) -> float:
        """Lowest shaded score minus highest unshaded. Big means unambiguous."""
        on = [self.scores[c] for c in self.active if c in self.scores]
        off = [v for c, v in self.scores.items() if c not in set(self.active)]
        if not on:
            return 0.0
        return float(min(on) - (max(off) if off else 0))

    def as_note(self) -> str:
        return f"{', '.join(self.active)} (key plan, margin {self.margin:.0f})"


def cell_vocabulary(zone_labels: Iterable[str]) -> Set[str]:
    """
    Candidate cell names, taken from the organization's own zone leaves.

    Deriving the vocabulary from the taxonomy rather than a regex over the page
    is what makes the rest reliable. A bare pattern also matches the sheet
    border's grid references and any `D4`/`C6` in a dimension string, and that
    noise produced answers like `A1, C4, D3, D6, D7, D8, D9` on a sheet whose
    key plan only ever contained `A1` and `D3`.
    """
    vocabulary: Set[str] = set()
    for label in zone_labels or ():
        leaf = str(label or "").split(">")[-1].strip().upper()
        if leaf and len(leaf) <= MAX_CELL_CHARS and _CELL_SHAPE.match(leaf):
            vocabulary.add(leaf)
    return vocabulary


def _labels_on_page(page, vocabulary: Set[str]) -> List[Tuple[str, float, float]]:
    out: List[Tuple[str, float, float]] = []
    for word in page.get_text("words"):
        text = str(word[4]).strip().upper()
        if text in vocabulary:
            out.append((text, (word[0] + word[2]) / 2.0, (word[1] + word[3]) / 2.0))
    return out


def _densest_cluster(
    labels: Sequence[Tuple[str, float, float]], span: float = CLUSTER_SPAN
) -> List[Tuple[str, float, float]]:
    """
    The tightest group of distinct cell names -- i.e. the key plan.

    A drawing may print `A1` in its border grid, in a schedule and in the key
    plan. Only the key plan has most of the vocabulary packed into a few
    inches, so the densest cluster is the diagram.
    """
    best: List[Tuple[str, float, float]] = []
    best_count = 0
    for _name, ax, ay in labels:
        group = [
            item
            for item in labels
            if abs(item[1] - ax) <= span and abs(item[2] - ay) <= span
        ]
        distinct = len({item[0] for item in group})
        if distinct > best_count:
            best_count, best = distinct, group
    return best


def _shading_scores(page, cluster: Sequence[Tuple[str, float, float]]) -> dict:
    """
    Count stroke midpoints falling inside each cell's probe box.

    Hatching is drawn as many short parallel strokes, so a shaded cell is dense
    with path midpoints and an unshaded one is empty. Midpoint containment
    rather than rectangle intersection matters: a hatch line's bounding box can
    reach into the next cell, and intersection counted those, which is what
    made a neighbouring cell score 13 against a true cell's 46.
    """
    import pymupdf

    try:
        drawings = page.get_drawings()
    except Exception as exc:  # pragma: no cover - depends on the file
        logger.debug("Could not read drawings (%s)", type(exc).__name__)
        return {}

    midpoints = [
        (
            (d["rect"].x0 + d["rect"].x1) / 2.0,
            (d["rect"].y0 + d["rect"].y1) / 2.0,
        )
        for d in drawings
    ]

    scores: dict = {}
    for name, cx, cy in cluster:
        box = pymupdf.Rect(
            cx - PROBE_HALF, cy - PROBE_HALF, cx + PROBE_HALF, cy + PROBE_HALF
        )
        count = sum(
            1 for mx, my in midpoints if box.x0 <= mx <= box.x1 and box.y0 <= my <= box.y1
        )
        # A cell may be labelled more than once; keep its strongest evidence.
        scores[name] = max(scores.get(name, 0), count)
    return scores


def read_page(page, vocabulary: Set[str], *, page_number: int = 0,
              source_path: str = "") -> Optional[KeyPlanResult]:
    """One page's key plan, or None when there is nothing trustworthy to read."""
    if not vocabulary:
        return None

    labels = _labels_on_page(page, vocabulary)
    if len({name for name, _, _ in labels}) < MIN_CLUSTER_CELLS:
        return None

    cluster = _densest_cluster(labels)
    cells = sorted({name for name, _, _ in cluster})
    if len(cells) < MIN_CLUSTER_CELLS:
        return None

    scores = _shading_scores(page, cluster)
    if not scores:
        return None

    active = sorted(name for name, count in scores.items() if count >= HATCH_MIN_STROKES)
    # All-shaded is a fill pattern, not a location key; none-shaded is a legend.
    # Both are abstentions, not answers.
    if not active or len(active) > max(1, int(len(cells) * MAX_ACTIVE_SHARE)):
        return None

    return KeyPlanResult(
        active=tuple(active),
        cells=tuple(cells),
        scores=dict(scores),
        page=page_number,
        source_path=str(source_path or ""),
    )


def read_pdf(
    pdf_path, vocabulary: Set[str], *, max_pages: int = 1
) -> Optional[KeyPlanResult]:
    """
    Read the key plan from a PDF. Returns None on any failure at all.

    A missing file, an unreadable one, a scanned one, a PDF library that is not
    installed -- every one of those is an abstention, because the caller's
    fallback (the trained head plus the text matcher) is a perfectly good
    answer and must not be replaced by an exception.
    """
    if not vocabulary:
        return None
    path = Path(pdf_path) if pdf_path else None
    if path is None or not path.exists():
        return None

    try:
        import pymupdf
    except ImportError:
        logger.info("PyMuPDF is not installed; key plan extraction is unavailable")
        return None

    try:
        with pymupdf.open(str(path)) as document:
            for index in range(min(max_pages, document.page_count)):
                result = read_page(
                    document[index],
                    vocabulary,
                    page_number=index,
                    source_path=str(path),
                )
                if result is not None:
                    return result
    except Exception as exc:
        logger.debug("Key plan read failed for %s (%s)", path, type(exc).__name__)
        return None
    return None


def resolve_pdf(directory, *candidates) -> Optional[Path]:
    """
    Find a row's drawing in ``directory``, or None.

    Workbooks record the PDF by a path that belongs to the server it was
    processed on -- ``/mnt/volume_tor1_06/edde/...`` -- which does not exist on
    a client machine. Only the file *name* survives the trip, so the name is
    matched against a folder the operator points at.

    Sheet sets also get versioned on the way out (``BENZ-004363.pdf`` becomes
    ``BENZ-004363_1.00.pdf``), so a stem match is tried after an exact one. A
    stem that matches more than one file is ambiguous and refuses.
    """
    if not directory:
        return None
    folder = Path(directory)
    if not folder.is_dir():
        return None

    names = []
    for candidate in candidates:
        text = str(candidate or "").strip()
        if not text:
            continue
        # Split on both separators: the recorded path is POSIX, the client is
        # Windows, and PurePath on either one alone gets it wrong.
        names.append(text.replace("\\", "/").rstrip("/").split("/")[-1])

    for name in names:
        exact = folder / name
        if exact.is_file():
            return exact

    for name in names:
        stem = Path(name).stem
        if not stem:
            continue
        matches = sorted(folder.glob(f"{stem}*.pdf")) + sorted(
            folder.glob(f"{stem}*.PDF")
        )
        unique = sorted({m.resolve() for m in matches})
        if len(unique) == 1:
            return unique[0]
        if len(unique) > 1:
            logger.debug("%r matches %d files in %s; refusing", stem, len(unique), folder)
            return None
    return None


def resolve_zone_paths(
    active: Sequence[str], zone_labels: Sequence[str], text: str = ""
) -> List[str]:
    """
    Turn shaded cells into full taxonomy zone paths.

    The key plan gives the quadrant and nothing else. In the ``mbs`` taxonomy
    ``D3`` sits under ``Concourse 02``, ``Concourse 03``, ``Field Level
    Concourse`` **and** ``Lower Suite``, so a cell on its own does not identify
    a zone. The level has to come from the row's text -- BENZ-004360 says
    "mercedes benz club - field level".

    When the text names exactly one of the candidate levels, that wins. When it
    names none, or more than one, this refuses rather than guessing, which is
    the same tie-refusal the zero-shot building matcher uses.
    """
    if not active or not zone_labels:
        return []

    wanted = {str(cell).strip().upper() for cell in active}
    haystack = re.sub(r"[^a-z0-9]+", " ", str(text or "").lower())

    resolved: List[str] = []
    for cell in sorted(wanted):
        candidates = [
            label
            for label in zone_labels
            if str(label).split(">")[-1].strip().upper() == cell
        ]
        if not candidates:
            continue
        if len(candidates) == 1:
            resolved.append(candidates[0])
            continue

        best = _best_by_level(candidates, haystack)
        if best is not None:
            resolved.append(best)
        else:
            logger.debug(
                "Key plan cell %s maps to %d zones and the text does not "
                "name a level; refusing",
                cell,
                len(candidates),
            )
    return resolved


# Words shared by most level names, so they cannot distinguish one from another.
_LEVEL_STOPWORDS = frozenset({"level", "floor", "the", "of", "and"})


def _level_tokens(label: str) -> Set[str]:
    """
    The words in a level name that can be looked for in a row's text.

    Pure numbers are dropped. A drawing is covered in them -- sheet numbers,
    grid references, dates, revision counts -- so "01" from the sheet number
    `A-001` scored `Concourse 01` exactly as highly as `field` scored
    `Field Level Concourse`, and the tie refused a resolvable row.

    The cost is that levels distinguished ONLY by a number (`Concourse 01` vs
    `Concourse 02`) can no longer be told apart, and those rows now refuse.
    That is the honest outcome: if the only difference is a digit that also
    appears three other ways on the same sheet, the text does not actually say
    which level it means.
    """
    level = str(label).split(">")[0]
    return {
        token
        for token in re.sub(r"[^a-z0-9]+", " ", level.lower()).split()
        if token and token not in _LEVEL_STOPWORDS and not token.isdigit()
    }


def _best_by_level(candidates: Sequence[str], haystack: str) -> Optional[str]:
    """
    Pick the candidate whose LEVEL the row's text names, or None.

    Only the first path component is scored. The key plan has already given us
    the quadrant, and the middle component ("Quadrant A") never appears in
    prose -- requiring it matched nothing at all.

    Tokens are weighted by **inverse frequency across the candidate levels**,
    the same idea the cross-org ranker uses. Plain overlap does not work here:
    `mbs` offers `Concourse 01/02/03`, `Field Level Concourse` and
    `Lower Suite` for one cell, so the word "concourse" is shared by four of
    the five and a sheet saying "field level" scored every concourse equally.
    Weighting drops "concourse" to near nothing and lets "field" decide.

    A tie, or no evidence at all, refuses rather than guessing.
    """
    words = set(haystack.split())
    token_sets = {label: _level_tokens(label) for label in candidates}
    token_sets = {k: v for k, v in token_sets.items() if v}
    if not token_sets:
        return None

    # How many candidate levels each token appears in.
    document_count: dict = {}
    for tokens in token_sets.values():
        for token in tokens:
            document_count[token] = document_count.get(token, 0) + 1
    total = len(token_sets)

    scored = []
    for label, tokens in token_sets.items():
        matched = tokens & words
        if not matched:
            continue
        # A token in every candidate carries no information; one unique to a
        # single candidate carries all of it.
        weight = sum(1.0 / document_count[token] for token in matched)
        possible = sum(1.0 / document_count[token] for token in tokens)
        scored.append((weight / possible if possible else 0.0, weight, label))

    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    if len(scored) > 1 and abs(scored[1][0] - scored[0][0]) < 1e-9:
        return None
    # Ignore an all-but-worthless match: "concourse" alone, shared by four of
    # five levels, is not evidence that the sheet means any one of them.
    if scored[0][1] < 1.0 / max(1, total):
        return None
    return scored[0][2]
