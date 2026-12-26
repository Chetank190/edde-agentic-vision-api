"""A ``model.ifc`` checked against what it promises, or against a facility team's own requirements (2026-12-22).

    vedde-agentic\\Scripts\\python.exe model3d\\ifc_check.py MODEL.ifc [MORE.ifc ...] [--ids THEIRS.ids] [--json OUT.json]

The requirements are written in buildingSMART's Information Delivery Specification (IDS 1.0, a final standard since
June 2024): an XML list of what a model must hold, for each kind of element (its attributes, property sets,
quantities and where it sits). ``model3d/baseline_model.ids`` is ours: one named storey with its source sheet,
scale and grade; walls on the storey; every room with its measured area, perimeter and height; every door with its
width, height and how it was found. A facility team can hand over its own IDS file (``--ids``) and see which of
its requirements our models meet.

``ifctester`` (IfcOpenShell's IDS checker, LGPL-3.0, pure Python) does the checking. ``build_model`` runs our IDS
after writing ``model.ifc`` and puts the outcome in ``report.json`` (``"ifc": {"ids": ...}``); it never fails a
build. The schema and geometry checks of learning/45 stay as they were: IDS checks content, not geometry.

Exit code: 0 when every file meets every specification, 1 when any falls short, 2 when a file cannot be read.
learning/45.
"""
import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

OUR_IDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_model.ids")
EXAMPLES = 3  # failing elements named per specification


def _label(el) -> str:
    name = getattr(el, "Name", None)
    return f"{el.is_a()} {name}" if name else f"{el.is_a()} #{el.id()}"


def _facet(r) -> str:
    """One requirement in words: "OverallWidth attribute", "Qto_SpaceBaseQuantities.NetFloorArea", "part of ..."."""
    kind = type(r).__name__
    if kind == "Attribute":
        return f"{r.name} attribute"
    if kind == "Property":
        return f"{r.propertySet}.{r.baseName}"
    if kind == "PartOf":
        return f"part of {r.name}" + (f" ({r.relation})" if getattr(r, "relation", None) else "")
    return kind


def check_ifc(ifc_path: str, ids_path: str = OUR_IDS) -> Dict:
    """``{"ids", "specifications", "passed", "failed": [{"name", "applicable", "failing", "requirements",
    "examples"}]}``: each specification ``ifc_path`` falls short of, the requirements that failed and up to
    ``EXAMPLES`` of the elements that fail them."""
    import ifcopenshell
    from ifctester import ids

    spec = ids.open(ids_path)
    spec.validate(ifcopenshell.open(ifc_path))
    failed: List[Dict] = []
    for s in spec.specifications:
        if s.status:
            continue
        reqs = [_facet(r) for r in s.requirements if r.status is False]
        if not s.failed_entities and not reqs:  # the applicability's own count: none where one is required
            lo, hi = s.minOccurs, s.maxOccurs
            reqs = [f"{lo} to {hi} required, {len(s.applicable_entities)} found"]
        failed.append({"name": s.name, "applicable": len(s.applicable_entities), "failing": len(s.failed_entities),
                       "requirements": reqs, "examples": [_label(e) for e in list(s.failed_entities)[:EXAMPLES]]})
    n = len(spec.specifications)
    return {"ids": spec.info.get("title") or os.path.basename(ids_path), "specifications": n,
            "passed": n - len(failed), "failed": failed}


def short(result: Dict) -> Dict:
    """The part ``report.json`` keeps: how many specifications were met and the names of the others."""
    return {"met": result["passed"], "of": result["specifications"], "failed": [x["name"] for x in result["failed"]]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ifc", nargs="+", help="model.ifc files")
    ap.add_argument("--ids", default=OUR_IDS, help="the requirements (default: model3d/baseline_model.ids, ours)")
    ap.add_argument("--json", help="write every file's result to this JSON file")
    args = ap.parse_args(argv)
    results, code = [], 0
    for path in args.ifc:
        try:
            res = {"file": path, **check_ifc(path, args.ids)}
        except Exception as exc:  # noqa: BLE001 - one unreadable file is listed; the others are checked
            print(f"{path}: cannot check ({type(exc).__name__}: {exc})")
            results.append({"file": path, "error": f"{type(exc).__name__}: {exc}"})
            code = max(code, 2)
            continue
        results.append(res)
        print(f"{path}: {res['passed']} of {res['specifications']} specifications met ({res['ids']})")
        for x in res["failed"]:
            code = max(code, 1)
            eg = f"; e.g. {', '.join(x['examples'])}" if x["examples"] else ""
            print(f"  NOT MET  {x['name']}: {x['failing']} of {x['applicable']} elements, "
                  f"{'; '.join(x['requirements'])}{eg}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
    return code


if __name__ == "__main__":
    sys.exit(main())
