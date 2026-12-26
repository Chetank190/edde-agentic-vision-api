r"""One-time copy (fork) of what edde-agentic-vision-api still took from edde-api at run time.

    vedde-agentic\Scripts\python.exe scripts\port_edde.py --source "D:\BaseLINE CAD Services\edde-api" [--dry-run]
    ... --data      also copy the run-time data (models, sealed client files, config.ini, credentials.json)
    ... --force     overwrite files this folder already has (never the VISION_CHANGED ones)

edde-api is only read. The source is never guessed: ``--source`` must name an edde-api checkout. Every file is
printed as it is copied, and a file that already exists here is kept unless ``--force`` (after the fork the copies
are this folder's own; they drift from edde-api on purpose, and there is no sync). What is copied:

- EDDE's modules vision calls, to this folder's root under their own names (``import field_corrections`` keeps
  working): field_corrections, document_number_check, pdf_title_block, azure_analyze, azure_upload, __version__,
  and (2026-12-24) mongodb_utils: EDDE's builders of the cloud documents (ocr_data, final_output, …), so a wave
  queues the same shapes for baseline-cad-api;
- the EDDE server, ``edde_server/`` (the API the wizard calls; a wave runs ``edde_server_entry.py``);
- ``cloud_sync/`` without its command line (``__main__``): the server's maintenance loop drains its queue;
- their tests (``tests/test_edde_server_*``, ``tests/test_cloud_sync_*``, ``tests/test_subdir_org_plan``) and
  ``tests/fixtures/fake_edde.py``;
- with ``--data``: ``lib/*.joblib``, ``building_bifurcation/*.dat``, ``config.ini``, ``credentials.json``,
  ``config.example.ini``. Gitignored (but the example); a local file that differs is never overwritten.

The only change to the code: ``discipline_engine`` imports become ``vision_engine`` (this folder's copy of EDDE's
engine, ported 2026-11-29), plus the fixups listed in ``MODULE_FIXUPS`` / ``TEST_FIXUPS``. The manifest goes to
``vision_engine/PORTED.md`` (its "edde-api modules and server" section) with the source commit of every file.
"""
import argparse
import ast
import datetime as dt
import hashlib
import os
import re
import shutil
import subprocess
import sys
from typing import Callable, Dict, List, Optional

VISION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARKER = "field_corrections.py"  # only edde-api's root has it

MODULES = ["field_corrections.py", "document_number_check.py", "pdf_title_block.py", "azure_analyze.py",
           "azure_upload.py", "__version__.py", "mongodb_utils.py"]
CLOUD_SYNC = ["__init__.py", "client.py", "collections.py", "config.py", "queue.py", "serialize.py",
              "sync_runner.py"]
SERVER_DOCS = ["CURL_EXAMPLES.md"]
TESTS = ["test_edde_server_api", "test_edde_server_attribution", "test_edde_server_cleaned",
         "test_edde_server_maintenance", "test_edde_server_org_check", "test_edde_server_rows",
         "test_edde_server_runconfig", "test_edde_server_store", "test_edde_server_worker", "test_subdir_org_plan",
         "test_cloud_sync_client", "test_cloud_sync_collections", "test_cloud_sync_config", "test_cloud_sync_queue",
         "test_cloud_sync_serialize", "test_cloud_sync_sync_runner", "test_mongodb_bson_safe", "test_source_user_id"]
FIXTURES = ["fake_edde.py"]
DATA = ["config.ini", "credentials.json", "config.example.ini", "lib/building_model.joblib",
        "lib/discipline_model.joblib", "lib/building_ranker.joblib"]
DATA_DIRS = {"building_bifurcation": ".dat"}
SECRET_DATA = {"config.ini", "credentials.json"}  # the manifest names them, nothing more

# This folder's own changes to a copied file, made by the port itself so a re-run gives the same file.
MODULE_FIXUPS = {
    "edde_server/settings.py": [
        ('SCRIPT_NAME = "Engineering-Drawing-Data-Extraction.py"', 'SCRIPT_NAME = "edde_server_entry.py"'),
    ],
}
VISION_CHANGED = {
    "edde_server/settings.py": "the default script is edde_server_entry.py: the standalone service has no EDDE "
                               "pipeline script (the container also sets EDDE_SERVER_SCRIPT to it)",
    "edde_server/runconfig.py": "a config without summary_backend asks for no summary model: this app's script "
                                "loads none (vision writes the Summary); edde-api's defaulted to transformer "
                                "(2026-12-24, GET / reported the missing folder as a fault)",
}
TEST_FIXUPS = {
    "test_subdir_org_plan": [
        ('MAIN = Path(__file__).resolve().parents[1] / "Engineering-Drawing-Data-Extraction.py"\n\n', ""),
    ],
    "test_edde_server_store": [
        ('assert s.script_path == tmp_path / "Engineering-Drawing-Data-Extraction.py"',
         'assert s.script_path == tmp_path / "edde_server_entry.py"'),
    ],
    # Python 3.12+ warns on invalid escapes ("\m", "\c", "\d"), a SyntaxError in a later version: the same
    # strings, with the backslash written as "\\".
    "test_edde_server_runconfig": [
        (r'dit_model_path = lib\model_dit_doctype\n"', r'dit_model_path = lib\\model_dit_doctype\n"'),
        (r'summary_model_path = lib\model_summary_large\n"', r'summary_model_path = lib\\model_summary_large\n"'),
        (r'building_bifurcation_dir = data\clients\n"', r'building_bifurcation_dir = data\\clients\n"'),
        (r'id_pattern = ^[A-Z]+-\d+$\n"', r'id_pattern = ^[A-Z]+-\\d+$\n"'),
        (r'== "^[A-Z]+-\d+$"', r'== "^[A-Z]+-\\d+$"'),
    ],
}
TEST_FIXUP_NOTES = {
    "test_subdir_org_plan": "the MAIN constant (EDDE's pipeline script) removed",
    "test_edde_server_store": "the default script it expects is edde_server_entry.py",
    "test_edde_server_runconfig": "backslashes written as \\\\ (Python 3.12+ invalid-escape warning; same strings)",
}
# Tests about EDDE's pipeline script itself, which this service does not have.
TEST_DROPS = {
    "test_subdir_org_plan": ["test_pipeline_switches_the_org_context_before_each_sub_directory_batch"],
}
# vision_engine modules the copied code imports: checked against edde-api's (port_engine's rewrite), not copied.
ENGINE_CHECK = ["edde_authors.py", "org_locations_fetch.py", "org_metadata_api.py", "edde_org.py"]
# edde_building.py is vision's own (port_engine VISION_CHANGED); field_corrections uses only these from it.
EDDE_BUILDING_USED = ["_norm", "canonical_site", "findable_in_text"]

_FROM = re.compile(r"^(\s*)from discipline_engine((?:\.\w+)*) import", re.M)
_IMPORT = re.compile(r"^(\s*)import discipline_engine((?:\.\w+)*)", re.M)


def rewrite_module(text: str) -> str:
    """edde-api's engine imports (``discipline_engine``) become this folder's copy (``vision_engine``)."""
    text = _FROM.sub(r"\1from vision_engine\2 import", text)
    return _IMPORT.sub(r"\1import vision_engine\2", text)


def rewrite_test(text: str) -> str:
    """As ``rewrite_module``, and monkeypatch targets / module names in strings too."""
    return rewrite_module(text).replace("discipline_engine", "vision_engine")


def _drop_test(text: str, name: str) -> str:
    new, n = re.subn(rf"^def {name}\(.*?\n(?=\S|\Z)", "", text, flags=re.M | re.S)
    if n != 1:
        raise ValueError(f"test {name} not found once")
    return new


def _apply(text: str, fixups, label: str) -> str:
    for old, new in fixups:
        if text.count(old) != 1:
            raise ValueError(f"{label}: fixup text not found exactly once: {old[:60]!r}")
        text = text.replace(old, new)
    return text


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def change_kind(old: str, new: str) -> str:
    """Is ``new`` the same code as ``old`` (formatting, and whitespace inside docstrings, aside)?"""
    def norm(src):
        tree = ast.parse(src)
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                    and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                body[0].value.value = " ".join(body[0].value.value.split())
        return ast.dump(tree)
    try:
        return "formatting only (same code)" if norm(old) == norm(new) else "code change"
    except SyntaxError:
        return "code change"


def copy_file(src: str, dst: str, rewrite: Callable[[str], str], dry_run: bool, keep_existing: bool = False,
              fixups=(), drops=(), header: str = "") -> Dict[str, str]:
    """Copy one text file through ``rewrite`` (and fixups); print what happens. Returns the manifest entry."""
    with open(src, encoding="utf-8") as fh:
        text = rewrite(fh.read())
    text = _apply(text, fixups, dst)
    for name in drops:
        text = _drop_test(text, name)
    text = header + text
    entry = {"src": src, "dst": dst, "sha": _sha(text.encode("utf-8"))}
    if os.path.exists(dst):
        with open(dst, encoding="utf-8") as fh:
            same = fh.read() == text
        if same:
            entry["action"] = "unchanged"
        elif keep_existing:
            entry["action"] = "kept (vision change)"
        else:
            entry["action"] = "would overwrite" if dry_run else "overwritten"
    else:
        entry["action"] = "would copy" if dry_run else "copied"
    print(f"{entry['action']:>22}  {src}  ->  {dst}")
    if entry["action"] in ("copied", "overwritten"):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    return entry


def copy_data(src: str, dst: str, dry_run: bool, secret: bool = False) -> Dict[str, str]:
    """Copy one data file as bytes; a local file that differs is never overwritten."""
    with open(src, "rb") as fh:
        data = fh.read()
    entry = {"src": src, "dst": dst, "sha": "" if secret else _sha(data)}
    if os.path.exists(dst):
        with open(dst, "rb") as fh:
            entry["action"] = "unchanged" if fh.read() == data else "kept (local file differs)"
    else:
        entry["action"] = "would copy" if dry_run else "copied"
    print(f"{entry['action']:>26}  {src}  ->  {dst}")
    if entry["action"] == "copied":
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    return entry


def _git(source: str, *args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", source, *args], capture_output=True, text=True, timeout=60)
    except OSError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def engine_check(source: str, dest: str) -> List[str]:
    """Are the vision_engine modules the copied code imports the same as edde-api's (after port_engine's
    rewrite)? edde_building is vision's own, so only the functions field_corrections uses are compared."""
    sys.path.insert(0, os.path.join(VISION, "scripts"))
    from port_engine import rewrite_engine

    lines = []
    for name in ENGINE_CHECK:
        with open(os.path.join(source, "discipline_engine", name), encoding="utf-8") as fh:
            theirs = rewrite_engine(fh.read())
        with open(os.path.join(dest, "vision_engine", name), encoding="utf-8") as fh:
            ours = fh.read()
        lines.append(f"vision_engine/{name}: {'identical' if theirs == ours else 'DIFFERS from edde-api'}")

    def functions(path):
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}

    theirs = functions(os.path.join(source, "discipline_engine", "edde_building.py"))
    ours = functions(os.path.join(dest, "vision_engine", "edde_building.py"))
    for fn in EDDE_BUILDING_USED:
        same = fn in theirs and theirs.get(fn) == ours.get(fn)
        lines.append(f"vision_engine/edde_building.py {fn}(): {'identical' if same else 'DIFFERS from edde-api'}")
    for line in lines:
        print("engine check  " + line)
    return lines


MANIFEST_BEGIN = "<!-- port_edde: begin (written by scripts/port_edde.py) -->"
MANIFEST_END = "<!-- port_edde: end -->"


def write_manifest(dest: str, source: str, commit: Optional[str], dirty: Dict[str, str],
                   entries: List[Dict[str, str]], engine: List[str]) -> str:
    rel = lambda p, root: os.path.relpath(p, root).replace(os.sep, "/")  # noqa: E731
    out = [MANIFEST_BEGIN, "",
           "## edde-api modules and server (scripts/port_edde.py)", "",
           f"Copied {dt.date.today().isoformat()} from `{source}`, commit `{commit or 'unknown (not a git checkout)'}`. "
           "A one-time fork: these files are now this folder's own and drift from edde-api on purpose (no sync). "
           "`discipline_engine` imports became `vision_engine`; any other change is listed under "
           "\"This folder's changes\".", ""]
    if dirty:
        out.append("Files that had uncommitted changes in edde-api when copied (the working tree was copied):")
        out += [f"- `{path}`: {note}" for path, note in sorted(dirty.items())]
        out.append("")
    out += ["| file here | from edde-api | sha256 (12) | |", "|---|---|---|---|"]
    for e in entries:
        out.append(f"| `{rel(e['dst'], dest)}` | `{rel(e['src'], source)}` | {e['sha'] or '(secret: not hashed)'} "
                   f"| {e['action']} |")
    out += ["", "This folder's changes to copied files:", ""]
    out += [f"- `{path}`: {why}" for path, why in VISION_CHANGED.items()]
    out += [f"- `tests/{name}.py`: {why}" for name, why in TEST_FIXUP_NOTES.items()]
    out += [f"- `tests/{name}.py`: dropped `{fn}` (it reads EDDE's pipeline script, which this service does not "
            "have)" for name, fns in TEST_DROPS.items() for fn in fns]
    out += ["", "vision_engine modules the copied code imports, compared with edde-api's at the source commit:", ""]
    out += [f"- {line}" for line in engine]
    out += ["", MANIFEST_END]
    block = "\n".join(out) + "\n"
    path = os.path.join(dest, "vision_engine", "PORTED.md")
    text = ""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    if MANIFEST_BEGIN in text:
        head, rest = text.split(MANIFEST_BEGIN, 1)
        tail = rest.split(MANIFEST_END, 1)[1].lstrip("\n")
        text = head + block + ("\n" + tail if tail else "")
    else:
        text = text.rstrip("\n") + "\n\n" + block
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"manifest  {path}")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", required=True, help="edde-api's root folder (only read)")
    ap.add_argument("--dest", default=VISION, help="this folder (default)")
    ap.add_argument("--dry-run", action="store_true", help="print what would be copied, write nothing")
    ap.add_argument("--data", action="store_true", help="also copy the run-time data (gitignored)")
    ap.add_argument("--force", action="store_true", help="overwrite copies already here (not VISION_CHANGED)")
    args = ap.parse_args(argv)
    source, dest = os.path.abspath(args.source), os.path.abspath(args.dest)
    if not os.path.isfile(os.path.join(source, MARKER)):
        ap.error(f"{source} is not edde-api (no {MARKER} in it)")

    commit = _git(source, "rev-parse", "HEAD")
    print(f"source {source}  commit {commit or '?'}{'  (dry run)' if args.dry_run else ''}")
    entries, dirty = [], {}

    def note_dirty(rel):
        status = _git(source, "status", "--porcelain", "--", rel)
        if status:
            note = "uncommitted change (" + status.split()[0] + ")"
            head = _git(source, "show", f"HEAD:{rel}") if rel.endswith(".py") else None
            if head is not None:
                with open(os.path.join(source, rel), encoding="utf-8") as fh:
                    note += ": " + change_kind(head, fh.read().strip())
            dirty[rel] = note

    def code(rel_src, rel_dst, rewrite, **kw):
        note_dirty(rel_src)
        keep = rel_dst in VISION_CHANGED or not args.force
        entries.append(copy_file(os.path.join(source, rel_src), os.path.join(dest, rel_dst), rewrite,
                                 args.dry_run, keep_existing=keep, **kw))

    for name in MODULES:
        code(name, name, rewrite_module)
    server = sorted(n for n in os.listdir(os.path.join(source, "edde_server")) if n.endswith(".py"))
    for name in server + SERVER_DOCS:
        rel = f"edde_server/{name}"
        code(rel, rel, rewrite_module if name.endswith(".py") else (lambda t: t), fixups=MODULE_FIXUPS.get(rel, ()))
    for name in CLOUD_SYNC:
        code(f"cloud_sync/{name}", f"cloud_sync/{name}", rewrite_module)
    for name in TESTS:
        header = (f"# Ported from edde-api tests/{name}.py (commit {(commit or '?')[:7]}) by scripts/port_edde.py;\n"
                  "# see vision_engine/PORTED.md.\n")
        code(f"tests/{name}.py", f"tests/{name}.py", rewrite_test, fixups=TEST_FIXUPS.get(name, ()),
             drops=TEST_DROPS.get(name, ()), header=header)
    for name in FIXTURES:
        code(f"tests/fixtures/{name}", f"tests/fixtures/{name}", rewrite_test)

    if args.data:
        files = list(DATA)
        for folder, ext in DATA_DIRS.items():
            files += sorted(f"{folder}/{n}" for n in os.listdir(os.path.join(source, folder)) if n.endswith(ext))
        for rel in files:
            entries.append(copy_data(os.path.join(source, rel), os.path.join(dest, rel), args.dry_run,
                                     secret=rel in SECRET_DATA))

    engine = engine_check(source, dest)
    if not args.dry_run:
        write_manifest(dest, source, commit, dirty, entries, engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
