"""Extract routing: sheet kind → cheap-first vs full agent, with escalation.

Modes (``--route``):
- ``auto`` / ``cheap_first``: searchable sheets start with a smaller overview, longer text
  digest and fewer steps; escalate to the full agent when Document # or title is blank.
- ``always_agent``: every sheet gets the full agent settings (no cheap pass). ``run_extract``'s
  default since 2026-11-20: the cheap pass's 800 px ``detail=low`` overview cost the revision
  columns (luna on the 167: Revision Number 120-124 → 130, Date 107-112 → 121, Status 110-114 →
  117; terra on the hold-out: 27 → 32 and 17 → 21, nothing lost) and saved no money (the full
  route caches more of each prompt). learning/17.

Scans and rasters always use the full agent (no useful text digest).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Optional

from sheet_kind import SheetKind

CRITICAL_FIELDS = ("document_number", "title")


@dataclass(frozen=True)
class ExtractPlan:
    """Settings for one ``run_task`` call (or the escalate follow-up)."""
    label: str  # cheap | full | escalate
    overview_max_px: int
    max_steps: int
    digest_chars: int
    overview_detail: str  # high | low (Azure image detail on the overview only)
    escalate: bool = False

    def summary(self) -> dict:
        return asdict(self)


CHEAP = ExtractPlan(
    label="cheap",
    overview_max_px=800,
    max_steps=6,
    digest_chars=3000,
    overview_detail="low",
    escalate=True,
)
FULL = ExtractPlan(
    label="full",
    overview_max_px=1600,
    max_steps=10,
    digest_chars=1500,
    overview_detail="high",
    escalate=False,
)
ESCALATE = replace(FULL, label="escalate", escalate=False)


def plan_for(kind: SheetKind, route_mode: str = "auto") -> ExtractPlan:
    """First-pass plan for this sheet under ``route_mode``."""
    mode = (route_mode or "auto").strip().lower()
    if mode in ("always_agent", "full", "agent"):
        return FULL
    if mode not in ("auto", "cheap_first", "cheap"):
        raise ValueError(f"unknown route mode {route_mode!r}")
    if kind.route == "full_agent" or kind.kind in ("scan", "raster"):
        return FULL
    return CHEAP


def needs_escalate(answer: Optional[dict], status: str) -> bool:
    """True when the cheap pass left a critical field blank or did not submit."""
    if status not in ("submitted", "no_submit"):
        return True
    a = answer or {}
    # a manual has no Document #: only its title is critical (SO-20260396 GEN-07372 / 07373, learning/30)
    manual = str(a.get("document_type") or "").strip().lower() == "manual"
    for f in CRITICAL_FIELDS:
        if manual and f == "document_number":
            continue
        v = a.get(f)
        if v is None or (isinstance(v, str) and not v.strip()):
            return True
    return False


def revision_mark_missing(answer: Optional[dict], text: Optional[str]) -> bool:
    """The first pass read a revision row (its description or date) but not its mark, and the text layer does not
    print that row, so cleaning cannot find the mark itself (the PDF revision-row rule). SO-20260396 S101-S103:
    a revision table drawn as lines, luna read row 8 without its "8" three times; terra read it (learning/30)."""
    from extract.evidence import printed_in

    a = answer or {}
    if str(a.get("revision_number") or "").strip():
        return False
    name, date = str(a.get("revision_name") or "").strip(), str(a.get("revision_date_printed") or "").strip()
    if not name and not date:
        return False
    return not (text and name and printed_in(name, text, "revision_name"))


def should_escalate(plan: ExtractPlan, answer: Optional[dict], status: str, other_model: bool = False,
                    text: Optional[str] = None) -> bool:
    """Run the escalate pass? With one model only a cheap pass escalates (a full pass would repeat
    itself). With a second model (``run_extract --escalate-deployment``: luna first, terra after)
    every first pass escalates when it leaves Document # or the title blank, scans included, or reads a
    revision row without its mark that the text layer does not print (``revision_mark_missing``)."""
    if (plan.escalate or other_model) and needs_escalate(answer, status):
        return True
    # scans too (learning/35): turned off for scans on 2026-12-08 (SO-20260397: 40 of 287 sheets to terra for CA$2.22,
    # a mark on 5) and back the same day: 4 labelled UHN scans lost the right mark without it, and with the new
    # prompt the trigger fires on 3 of 30 of those old scans, not 40 of 287
    return other_model and status in ("submitted", "no_submit") and revision_mark_missing(answer, text)


def org_prompt_block(org_ctx, *, disciplines=None, max_sites: int = 40, max_statuses: int = 40,
                     max_disciplines: int = 30) -> str:
    """Short org rules for the system prompt (sites, statuses, discipline names).

    Author lists are intentionally omitted: they are large and blow the prompt cache.
    ``disciplines`` is the org taxonomy list (primary names only), passed separately from
    the field-corrections context.
    """
    sites, statuses, discs = [], [], []
    if org_ctx is not None and getattr(org_ctx, "ctx", None):
        ctx = org_ctx.ctx
        sites = list(getattr(ctx, "site_names", None) or [])[:max_sites]
        raw_status = getattr(ctx, "revision_statuses", None) or []
        for s in raw_status:
            if isinstance(s, dict):
                name = s.get("name") or s.get("value") or s.get("status")
            else:
                name = s
            if name and str(name).strip() and str(name).strip() not in statuses:
                statuses.append(str(name).strip())
            if len(statuses) >= max_statuses:
                break
    for d in disciplines or []:
        name = str(d).strip()
        if name and name not in discs:
            discs.append(name)
        if len(discs) >= max_disciplines:
            break
    if not sites and not statuses and not discs:
        return ""
    lines = ["Org context for this sheet (use only when printed evidence matches):"]
    if sites:
        lines.append("Known sites: " + "; ".join(sites) + ".")
        lines.append("Site must be one of these when the sheet names it; never a city or street.")
    if statuses:
        lines.append("Known revision statuses: " + "; ".join(statuses) + ".")
        lines.append("Revision status only when a stamp or revision row says so; prefer these spellings.")
    if discs:
        lines.append("Known disciplines: " + "; ".join(discs) + ".")
        lines.append(
            "discipline_printed: copy the word printed on the sheet; when it is a near-match, "
            "prefer one of these spellings (do not invent a discipline from the drawing content).")
    return "\n".join(lines)
