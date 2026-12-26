"""The per-drawing cost table (CAD, as Azure bills it) from the reads runs keep (learning/42).

    vedde-agentic\\Scripts\\python.exe scripts\\cost_matrix.py <work folder or reads.jsonl> [...]

Each EDDE server wave and run_extract run writes ``.edde_vision/reads.jsonl``: one line per drawing read,
with its tokens, CA$ (``usage.cad``) and whether it went on to Terra (``escalated``). Each drawing counts
once, at its latest read. Prints one row per folder given and one for all of them: drawings, mean, median,
min, 90 % under, max, per 1,000 drawings and the share escalated.
"""
import json
import os
import statistics
import sys
from typing import Dict, List

HEADER = ("| Group | Drawings | Mean | Median | Min | 90 % under | Max | Per 1,000 (mean) | To Terra |\n"
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|")


def _reads_path(p: str) -> str:
    if p.endswith(".jsonl"):
        return p
    for cand in (os.path.join(p, ".edde_vision", "reads.jsonl"), os.path.join(p, "reads.jsonl")):
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(f"no reads.jsonl under {p}")


def cost_rows(sources: Dict[str, str]) -> List[dict]:
    """{group: reads.jsonl} -> one row per drawing (its latest read): group, cad, escalated, kind, seconds."""
    rows = []
    for group, path in sources.items():
        latest = {}
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    latest[r.get("rel") or r.get("uid")] = r
        for r in latest.values():
            kind = r.get("sheet_kind")
            kind = kind.get("kind") if isinstance(kind, dict) else kind
            rows.append({"group": group, "cad": float((r.get("usage") or {}).get("cad") or 0.0),
                         "escalated": bool(r.get("escalated")), "kind": str(kind or ""),
                         "seconds": float(r.get("seconds") or 0.0)})
    return rows


def summarize(rows: List[dict]) -> dict:
    v = sorted(r["cad"] for r in rows)
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": statistics.mean(v), "median": statistics.median(v), "min": v[0],
            "p90": v[min(len(v) - 1, int(0.9 * len(v)))], "max": v[-1], "per_1000": statistics.mean(v) * 1000,
            "escalated": sum(r["escalated"] for r in rows)}


def table_row(label: str, s: dict) -> str:
    return (f"| {label} | {s['n']} | {s['mean']:.4f} | {s['median']:.4f} | {s['min']:.4f} | {s['p90']:.4f} | "
            f"{s['max']:.4f} | {s['per_1000']:.2f} | {s['escalated'] / s['n']:.0%} |")


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print(__doc__)
        return 2
    sources = {os.path.basename(os.path.normpath(a)) if not a.endswith(".jsonl")
               else os.path.basename(os.path.dirname(os.path.dirname(a))): _reads_path(a) for a in args}
    rows = cost_rows(sources)
    print(HEADER)
    for group in sources:
        s = summarize([r for r in rows if r["group"] == group])
        if s["n"]:
            print(table_row(group, s))
    if len(sources) > 1:
        print(table_row("**All**", summarize(rows)))
    luna = [r for r in rows if not r["escalated"]]
    esc = [r for r in rows if r["escalated"]]
    if luna and esc:
        print(table_row("A Luna read", summarize(luna)))
        print(table_row("An escalated read (Luna, then Terra)", summarize(esc)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
