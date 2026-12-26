"""The floor levels a job's drawings print, and each storey's height from them (2026-12-22).

    vedde-agentic\\Scripts\\python.exe model3d\\levels.py FOLDER_OR_PDF [...] [--out levels.json]

Section and elevation sheets mark each floor with its name and its height above the job's datum: "LEVEL 3"
beside "+23' - 0\"". The hospital job (SO-20260400) prints them on 17 sheets, Level 1 +0'-0" to Level 7
+71'-6 1/2". No floor plan prints its own height, so this is where a storey's height and its elevation come
from (learning/46). Code only, no AI.

Only what the sheets agree on is kept:

* a level mark is the level's name alone on its line ("LEVEL 3", "BASEMENT", "ROOF", "3RD FLOOR"); a line like
  "LEVEL 6 400 BLOCK" is not one (another block of the building may stand at another height);
* its height is signed or marked EL ("+23' - 0\"", "-10'-0\"", "EL. 104.500"): an unsigned 11'-6" beside a level
  name is a dimension (a floor-to-floor string), not a datum; a non-zero "\u00b1" height is "about" (SO-20260396's
  "1st Floor \u00b17'-3\""), so only the datum's "\u00b10'-0\"" is taken;
* a height belongs to the nearest level name within ``REACH_PT``;
* a level's elevation is the value most of its marks give: at least ``MIN_MARKS`` marks and at least twice as
  many as any other value (HPHA's Basement: -10'-0" four times and -5'-0" four times, so none);
* numbered levels rise with their number, the roof and penthouse above them all, the basement below: a level out
  of that order is dropped (HPHA's ROOF +11'-7" belongs to a low block);
* a storey's height is the next level's elevation minus its own, Level N to Level N+1 only, 2.4 to 8 m.

``scan`` reads the marks of each sheet (its "observations"); ``level_table`` decides the levels from them;
``storey_info`` gives one storey's elevation and height with where they came from. A run keeps its observations
in ``3d_levels.json`` and adds new sheets' to them, so a level printed in an earlier wave still counts.

The same marks measure how a sheet is drawn: ``scan_scale`` keeps, for each section sheet, the printed height
of each storey over the gap drawn at the view's printed scale, and ``job_scale`` the factor that sheets of one
page size agree on (HPHA: 0.7418 on 4 sheets, drawn 1.348 times their printed scales; learning/48).
"""
import argparse
import collections
import glob
import json
import math
import os
import re
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # run as a script, too

from model3d.ftin import QUOTES, inches  # noqa: E402 - feet and inches read one way everywhere

REACH_PT = 80.0
MIN_MARKS = 2
STOREY_HEIGHT_M = (2.4, 8.0)

_IMPERIAL = re.compile(r"""^(?P<el>EL\.?\s*)?(?P<sign>[+\-\u00b1])?\s*(?P<ft>\d{1,3})\s*'\s*-?\s*(?P<inch>\d{1,4})"""
                       r"""(?:\s+(?P<num>\d{1,2})/(?P<den>\d{1,2}))?\s*"$""", re.I)
_METRIC = re.compile(r"^(?P<el>EL\.?\s*)?(?P<sign>[+\-\u00b1])?\s*(?P<m>\d{1,3}\.\d{3})\s*M?$", re.I)
_NAMES = [
    (re.compile(r"^LEVEL\s*-?\s*(\d{1,2})$", re.I), lambda m: f"Level {int(m.group(1))}"),
    (re.compile(r"^(\d{1,2})(ST|ND|RD|TH)\s+FLOOR$", re.I), lambda m: f"{int(m.group(1))}{m.group(2).lower()} Floor"),
    (re.compile(r"^(BASEMENT|GROUND FLOOR|MEZZANINE|PENTHOUSE|ROOF)$", re.I), lambda m: m.group(1).title()),
]
ABOVE_ALL = ("Roof", "Penthouse")
BELOW_ALL = ("Basement",)


def datum_m(text: str) -> Optional[float]:
    """A printed level height in metres ("+23' - 0\"" -> 7.0104), or None when the text is not one."""
    t = " ".join((text or "").translate(QUOTES).split())
    m = _IMPERIAL.match(t)
    if m:
        if not (m.group("sign") or m.group("el")):
            return None
        total = inches(m.group("ft"), m.group("inch"), m.group("num"), m.group("den"))  # model3d/ftin.py
        if total is None:
            return None
        v = total * 0.0254
        if m.group("sign") == "\u00b1" and v:  # "about 7'-3\"": only the datum is printed +-0
            return None
        return -v if m.group("sign") == "-" else v
    m = _METRIC.match(t)
    if m and (m.group("sign") or m.group("el")):
        v = float(m.group("m"))
        if m.group("sign") == "\u00b1" and v:
            return None
        return -v if m.group("sign") == "-" else v
    return None


def level_name(text: str) -> str:
    """The storey a level mark names ("LEVEL 03" -> "Level 3"), or "" when the line is more than a name."""
    t = " ".join((text or "").split())
    for rx, name in _NAMES:
        m = rx.match(t)
        if m:
            return name(m)
    return ""


def canonical(storey: str) -> str:
    """One spelling for a storey name: "Level 03" and "Level 3" are the same level."""
    m = re.match(r"^Level\s+0*(\d+)$", storey or "")
    return f"Level {int(m.group(1))}" if m else (storey or "")


def index_of(storey: str) -> Optional[Tuple[str, int]]:
    """("level", 3) for "Level 3", ("floor", 3) for "3rd Floor"; None for names with no number."""
    s = canonical(storey)
    m = re.match(r"^Level (\d+)$", s)
    if m:
        return "level", int(m.group(1))
    m = re.match(r"^(\d+)(st|nd|rd|th) Floor$", s)
    if m:
        return "floor", int(m.group(1))
    return None


def datum_marks(page) -> List[Tuple[str, str, float]]:
    """(storey, height as printed, metres) for every level mark on a fitz page."""
    lines = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            t = " ".join("".join(s["text"] for s in ln["spans"]).split())
            if t:
                x0, y0, x1, y1 = ln["bbox"]
                lines.append((t, ((x0 + x1) / 2, (y0 + y1) / 2)))
    names = [(level_name(t), c) for t, c in lines]
    names = [(n, c) for n, c in names if n]
    out = []
    if not names:
        return out
    for t, c in lines:
        v = datum_m(t)
        if v is None:
            continue
        n, cn = min(names, key=lambda nc: math.dist(nc[1], c))
        if math.dist(cn, c) <= REACH_PT:
            out.append((n, " ".join(t.translate(QUOTES).split()), round(v, 4)))
    return out


def _pdfs(paths: Iterable[str]) -> List[str]:
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "**", "*.pdf"), recursive=True))
        elif p.lower().endswith(".pdf") and os.path.isfile(p):
            out.append(p)
    return out


def scan(paths: Iterable[str], max_pages: int = 10) -> Dict[str, list]:
    """{sheet name: [[storey, printed, metres], ...]} for every PDF (or folder of PDFs) that prints level marks."""
    import fitz
    obs: Dict[str, list] = {}
    for pdf in _pdfs(paths):
        try:
            with fitz.open(pdf) as doc:
                marks = [list(m) for i, page in enumerate(doc) if i < max_pages for m in datum_marks(page)]
        except Exception:  # noqa: BLE001 - an unreadable PDF prints no levels
            continue
        if marks:
            obs[os.path.splitext(os.path.basename(pdf))[0]] = marks
    return obs


def level_table(observations: Dict[str, list]) -> dict:
    """{"levels": {storey: {"elevation_m", "printed", "marks", "sheets"}}, "dropped": {storey: why}}."""
    values: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    printed: Dict[Tuple[str, float], str] = {}
    sheets: Dict[str, set] = collections.defaultdict(set)
    for sheet, marks in observations.items():
        for storey, text, metres in marks:
            s = canonical(storey)
            values[s][round(float(metres), 4)] += 1
            printed.setdefault((s, round(float(metres), 4)), text)
            sheets[s].add(sheet)
    levels, dropped = {}, {}
    for s, counts in values.items():
        (best, n), *rest = counts.most_common()
        other = rest[0][1] if rest else 0
        if n < MIN_MARKS:
            dropped[s] = f"one mark only ({printed[(s, best)]})"
        elif n < 2 * other:
            dropped[s] = "its marks disagree: " + ", ".join(f"{printed[(s, v)]} x{k}" for v, k in counts.most_common(3))
        else:
            levels[s] = {"elevation_m": best, "printed": printed[(s, best)], "marks": n, "sheets": len(sheets[s])}
    # numbered levels rise with their number; the roof is above them all, the basement below
    for fam in ("level", "floor"):
        nums = {s: index_of(s)[1] for s in levels if index_of(s) and index_of(s)[0] == fam}
        for s, k in nums.items():
            e = levels[s]["elevation_m"]
            if any((k2 < k and levels[s2]["elevation_m"] >= e) or (k2 > k and levels[s2]["elevation_m"] <= e)
                   for s2, k2 in nums.items() if s2 != s):
                dropped[s] = f"out of order ({levels[s]['printed']})"
        for s in [s for s in nums if s in dropped]:
            levels.pop(s, None)
    numbered = [v["elevation_m"] for s, v in levels.items() if index_of(s)]
    for s in list(levels):
        e = levels[s]["elevation_m"]
        if numbered and ((s in ABOVE_ALL and e <= max(numbered)) or (s in BELOW_ALL and e >= min(numbered))):
            dropped[s] = f"out of order ({levels[s]['printed']})"
            levels.pop(s)
    return {"levels": dict(sorted(levels.items(), key=lambda kv: kv[1]["elevation_m"])), "dropped": dropped}


def storey_info(table: Optional[dict], storey: str) -> Optional[dict]:
    """One storey's elevation and height from ``level_table``: {"storey", "elevation_m", "printed", "height_m",
    "height_source", "elevation_source"}; None when the sheets print no elevation for it. ``height_m`` is None
    when the next level up is not printed (or out of range)."""
    if not table or not storey:
        return None
    s = canonical(storey)
    lv = (table.get("levels") or {}).get(s)
    if not lv:
        return None
    out = {"storey": s, "elevation_m": lv["elevation_m"], "printed": lv["printed"], "height_m": None,
           "elevation_source": f"{s} {lv['printed']} (level marks on {lv['sheets']} sheet(s) of the job)",
           "height_source": ""}
    idx = index_of(s)
    if idx:
        fam, k = idx
        nxt = next((n for n in table["levels"] if index_of(n) == (fam, k + 1)), None)
        if nxt:
            h = round(table["levels"][nxt]["elevation_m"] - lv["elevation_m"], 4)
            lo, hi = STOREY_HEIGHT_M
            if lo <= h <= hi:
                out["height_m"] = h
                out["height_source"] = (f"storey height from the level marks: {s} {lv['printed']} to "
                                        f"{nxt} {table['levels'][nxt]['printed']}")
    if out["height_m"] is None:
        out["height_source"] = f"no storey height: the level above {s} is not printed"
    return out


def load(path: str) -> dict:
    """A levels file (``save``): its observations, levels and dropped levels; empty when there is none."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def scan_scale(paths: Iterable[str], max_pages: int = 10) -> Dict[str, dict]:
    """{sheet name: {"page_pt": [w, h], "factors": [...]}} for every PDF whose titled sections print level marks
    a storey apart (``sheet_scale.level_gap_factors``): how the sheet is drawn against its printed scales."""
    import fitz
    from model3d.sheet_scale import level_gap_factors
    from model3d.views import find_views
    from page_source import open_page
    obs: Dict[str, dict] = {}
    for pdf in _pdfs(paths):
        name = os.path.splitext(os.path.basename(pdf))[0]
        try:
            with fitz.open(pdf) as doc:
                pages = [i for i, page in enumerate(doc) if i < max_pages and len(datum_marks(page)) >= 2]
            for i in pages:
                with open_page(pdf, i) as page:
                    est = level_gap_factors(page, find_views(page))
                    if est:
                        key = name if i == 0 or name not in obs else f"{name} p{i + 1}"
                        obs[key] = {"page_pt": [round(page.width), round(page.height)],
                                    "factors": [round(e.factor, 4) for e in est]}
        except Exception:  # noqa: BLE001 - an unreadable PDF measures nothing
            continue
    return obs


def _paper(w: float, h: float) -> Tuple[float, float]:
    return (min(w, h), max(w, h))


def job_scale(scale_observations: Dict[str, dict], twin_observations: Optional[Dict[str, dict]] = None) -> dict:
    """The factor the job's section sheets agree on, for each page size: {"by_page": [{"page_pt", "factor",
    "sheets", "gaps", "corrects"}]}. A sheet counts when at least two of its storey gaps agree; a page size needs
    two such sheets that agree with each other (``sheet_scale.decide``). A page size with no such sections takes
    the factor its views reissued full size agree on (``twin_observations``, ``model3d/twins.py``): at least three
    within 1 %, ``{"page_pt", "factor", "sheets", "twins", "kind": "reissued views", "corrects"}``."""
    from model3d.sheet_scale import Estimate, decide
    groups: Dict[Tuple[float, float], list] = collections.defaultdict(list)
    for sheet, o in sorted((scale_observations or {}).items()):
        d = decide([Estimate(f, "level marks", sheet) for f in o.get("factors") or []], min_agree=2)
        if d:
            groups[_paper(*o["page_pt"])].append((sheet, o, d))
    out = []
    for paper, sheets in groups.items():
        top = decide([Estimate(d["factor"], "level marks", sh) for sh, _, d in sheets], min_agree=2)
        if not top:
            continue
        keep = [(sh, o, d) for sh, o, d in sheets if abs(d["factor"] - top["factor"]) <= 0.01 * top["factor"]]
        gaps = [f for _, o, d in keep for f in o["factors"] if abs(f - d["factor"]) <= 0.01 * d["factor"]]
        f = round(sorted(gaps)[len(gaps) // 2], 4)
        out.append({"page_pt": list(keep[0][1]["page_pt"]), "factor": f, "sheets": [sh for sh, _, _ in keep],
                    "gaps": len(gaps), "corrects": abs(f - 1.0) > 0.02})
    covered = {_paper(*b["page_pt"]) for b in out}
    twins: Dict[Tuple[float, float], list] = collections.defaultdict(list)
    for key, o in sorted((twin_observations or {}).items()):
        twins[_paper(*o["page_pt"])].append((key, o))
    for paper, obs in twins.items():
        if paper in covered:   # the page size's own section sheets come first
            continue
        d = decide([Estimate(o["factor"], "reissued view", key) for key, o in obs])
        if not d:
            continue
        keep = [o for _, o in obs if abs(o["factor"] - d["factor"]) <= 0.01 * d["factor"]]
        out.append({"page_pt": list(keep[0]["page_pt"]), "factor": d["factor"],
                    "sheets": sorted({o["sheet"] for o in keep}), "twins": len(keep), "kind": "reissued views",
                    "corrects": d["corrects"]})
    return {"by_page": out}


def job_scale_for(levels: Optional[dict], width: float, height: float, tol: float = 0.01) -> Optional[dict]:
    """The job's factor for a sheet of this page size (``job_scale``), or None."""
    for b in ((levels or {}).get("scale") or {}).get("by_page") or []:
        pw, ph = _paper(*b["page_pt"])
        w, h = _paper(width, height)
        if abs(w - pw) <= tol * pw and abs(h - ph) <= tol * ph:
            return b
    return None


def save(path: str, observations: Dict[str, list], scale_observations: Optional[Dict[str, dict]] = None,
         twin_observations: Optional[Dict[str, dict]] = None, view_scales: Optional[Dict[str, dict]] = None) -> dict:
    """Write ``observations`` and the table decided from them, and the section sheets' scale observations and the
    views reissued full size (``model3d/twins.py``) with the job's factors (``job_scale``); returns what was
    written."""
    data = {"observations": observations, **level_table(observations)}
    if scale_observations is not None:
        data["scale_observations"] = scale_observations
    if twin_observations:
        data["twin_observations"] = twin_observations
    if scale_observations is not None or twin_observations:
        data["scale"] = job_scale(scale_observations or {}, twin_observations)
    if view_scales:
        data["view_scales"] = view_scales
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, path)
    return data


def update(path: str, pdfs: Sequence[str]) -> dict:
    """Add the level marks of ``pdfs`` to the levels file at ``path`` (a later sheet of the same name replaces
    an earlier one's marks), and their sections' scale observations, and write it again."""
    old = load(path)
    obs = dict(old.get("observations") or {})
    obs.update(scan(pdfs))
    so = dict(old.get("scale_observations") or {})
    so.update(scan_scale(pdfs))
    return save(path, obs, so, old.get("twin_observations"), old.get("view_scales"))


def add_twins(path: str, twin_observations: Dict[str, dict]) -> dict:
    """Add views matched to their full-size reissues (``model3d/twins.py``) to the levels file at ``path``; the
    page sizes' factors are decided again. Earlier observations stay: a view rebuilt at its reissue's scale is no
    longer on its label, so it is not observed again."""
    old = load(path)
    tw = dict(old.get("twin_observations") or {})
    tw.update(twin_observations or {})
    return save(path, old.get("observations") or {}, old.get("scale_observations") or {}, tw, old.get("view_scales"))


def view_key(sheet: str, page: int, title: str) -> str:
    """The key of one view in the levels file's "view_scales": its sheet, page and title."""
    return f"{sheet}|{int(page or 0)}|{' '.join((title or '').upper().split())}"


def add_view_scales(path: str, view_scales: Dict[str, dict]) -> dict:
    """Add views' scales corrected by the building's grid (``model3d/floor_scale.py``) to the levels file at
    ``path``, its other contents untouched; returns the file's contents."""
    data = load(path)
    vs = dict(data.get("view_scales") or {})
    vs.update(view_scales or {})
    data["view_scales"] = vs
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, path)
    return data


def view_scale_for(levels: Optional[dict], sheet: str, page: int, title: str) -> Optional[dict]:
    """The scale the building's grid corrected this view to (``add_view_scales``), or None."""
    return ((levels or {}).get("view_scales") or {}).get(view_key(sheet, page, title))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="PDFs or folders of PDFs (a job)")
    ap.add_argument("--out", help="write the observations and the levels to this JSON file")
    args = ap.parse_args(argv)
    obs, so = scan(args.paths), scan_scale(args.paths)
    data = save(args.out, obs, so) if args.out else {"observations": obs, **level_table(obs), "scale": job_scale(so)}
    print(f"{len(obs)} sheet(s) print level marks")
    for s, v in data["levels"].items():
        info = storey_info(data, s)
        h = f", storey height {info['height_m']:.3f} m" if info and info["height_m"] else ""
        print(f"  {s:14s} {v['printed']:>16s} = {v['elevation_m']:8.3f} m ({v['marks']} marks, {v['sheets']} sheets){h}")
    for s, why in data["dropped"].items():
        print(f"  {s:14s} dropped: {why}")
    for b in data["scale"]["by_page"]:
        w, h = b["page_pt"]
        print(f"  scale on {w} x {h} pt sheets: drawn x{1 / b['factor']:.3f} their printed scales "
              f"({b['gaps']} storey gaps on {len(b['sheets'])} sheets: {', '.join(b['sheets'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
