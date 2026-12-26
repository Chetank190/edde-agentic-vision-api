r"""Copy EDDE's discipline / building engine into vision_engine (edde-api is only read).

    vedde-agentic\Scripts\python.exe scripts\port_engine.py --source "D:\BaseLINE CAD Services\edde-api" [--tests]

Made the port of 2026-11-29 (learning/27, vision_engine/PORTED.md). Re-running re-syncs from ``--source``:
every copied file is overwritten EXCEPT the ones edde-vision changed (``VISION_CHANGED``), which are left
as they are and listed, for EDDE's changes to be merged into them by hand. ``--tests`` also re-generates
tests/test_engine_*.py from edde-api's tests.
"""
import argparse
import os
import re
import shutil
import sys

VISION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(VISION, "vision_engine")
TOP = ["classify", "discipline_admission", "discipline_prefix_gate", "discipline_late_merge",
       "discipline_text_filters", "discipline_rules_engine"]
# edde-vision's own versions: never overwritten (PORTED.md says what each changes)
VISION_CHANGED = {"_paths.py", "rules.py", "building_classify.py", "edde_building.py", "zone_variants.py",
                  "building_zeroshot.py"}


def rewrite_engine(text: str) -> str:
    for mod in TOP:
        text = re.sub(rf"^(\s*)from {mod} import", rf"\1from .{mod} import", text, flags=re.M)
        text = re.sub(rf"^(\s*)import {mod}\b", rf"\1from . import {mod}", text, flags=re.M)
    text = re.sub(r"^(\s*)from discipline_engine\.(\w+) import", r"\1from .\2 import", text, flags=re.M)
    text = re.sub(r"^(\s*)from discipline_engine import", r"\1from . import", text, flags=re.M)
    return text


def rewrite_test(text: str) -> str:
    for mod in TOP:
        text = re.sub(rf"^(\s*)from {mod} import", rf"\1from vision_engine.{mod} import", text, flags=re.M)
        text = re.sub(rf"^(\s*)import {mod} as (\w+)", rf"\1from vision_engine import {mod} as \2", text, flags=re.M)
        text = re.sub(rf"^(\s*)import {mod}\s*$", rf"\1from vision_engine import {mod}", text, flags=re.M)
        text = re.sub(rf"([\"']){mod}\.", rf"\1vision_engine.{mod}.", text)  # monkeypatch targets
    text = text.replace("discipline_engine", "vision_engine")
    return text


def port_engine(EDDE: str):
    os.makedirs(DEST, exist_ok=True)
    copied = []
    src_dir = os.path.join(EDDE, "discipline_engine")
    for name in sorted(os.listdir(src_dir)):
        if not name.endswith(".py"):
            continue
        if name in VISION_CHANGED:
            print(f"kept (vision change, merge EDDE's by hand): vision_engine/{name}")
            continue
        with open(os.path.join(src_dir, name), encoding="utf-8") as fh:
            text = fh.read()
        with open(os.path.join(DEST, name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(rewrite_engine(text))
        copied.append("discipline_engine/" + name)
    for mod in TOP:
        with open(os.path.join(EDDE, mod + ".py"), encoding="utf-8") as fh:
            text = fh.read()
        with open(os.path.join(DEST, mod + ".py"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(rewrite_engine(text))
        copied.append(mod + ".py")
    lib = os.path.join(VISION, "lib")
    os.makedirs(lib, exist_ok=True)
    for name in ("keywords.csv", "discipline_rules_spec.json"):
        shutil.copyfile(os.path.join(EDDE, "lib", name), os.path.join(lib, name))
        copied.append("lib/" + name)
    return copied


TESTS = ["test_building_artifact", "test_building_bifurcation", "test_building_classify", "test_building_loader",
         "test_building_ranker", "test_building_zeroshot", "test_building_zone_gate", "test_discipline_admission",
         "test_discipline_prefix_gate", "test_discipline_text_filters_metadata", "test_disclaimer_line_numbers",
         "test_edde_authors", "test_edde_building", "test_edde_config", "test_edde_model", "test_keyplan",
         "test_low_voltage_protection", "test_mechanical_general_ocr_refinement", "test_model_artifact",
         "test_model_classify", "test_model_config", "test_model_loader", "test_org_metadata_api_config",
         "test_org_taxonomy_api_only", "test_ported_classification_improvements", "test_score_batching",
         "test_subdiscipline_quality_fixes", "test_zone_variants"]


def _drop_test(text: str, name: str) -> str:
    """Remove one top-level test function (to the next line that starts in column 0)."""
    pattern = rf"^def {name}\(.*?\n(?=\S|\Z)"
    new, n = re.subn(pattern, "", text, flags=re.M | re.S)
    assert n == 1, name
    return new


# A ported test runs from this folder's tests/: files EDDE's tests take from edde-api's root (tests/.., or the
# working directory) come from this folder (config.VISION_ROOT: config.example.ini, lib/*.joblib, copied by
# port_edde.py --data), the sample drawings from the workspace beside it (config.WORKSPACE_ROOT), and two tests
# are about edde-api itself (its .gitignore; utils.process_drawing_text, which calls edde-api's own engine), so
# they are not ported.
_HERE = 'Path(__import__("config").VISION_ROOT)'
_WORKSPACE = 'Path(__import__("config").WORKSPACE_ROOT)'
FIXUPS = {
    "test_subdiscipline_quality_fixes": [
        ('cp.read(root / "config.example.ini"', f'cp.read({_HERE} / "config.example.ini"')],
    "test_building_zone_gate": [
        ('(ROOT / "lib" / "building_model.joblib").exists()',
         f'({_HERE} / "lib" / "building_model.joblib").exists()')],
    "test_keyplan": [
        ('ROOT = Path(__file__).resolve().parents[2] / "discipline_classification"',
         f'ROOT = {_WORKSPACE} / "discipline_classification"')],
    "test_model_config": [
        ('settings = load_building_settings(Path("config.example.ini"))',
         f'settings = load_building_settings({_HERE} / "config.example.ini")'),
        ('s = load_building_settings(Path("config.example.ini"))',
         f's = load_building_settings({_HERE} / "config.example.ini")')],
}
# This service has no org_metadata package, so the guard against its in-process Mongo fallback is the raise.
_ORG_DB_GUARD = ('''    import org_metadata.db as org_db_module

    monkeypatch.setattr(
        org_db_module,
        "get_org_db",
        lambda *_a, **_k: pytest.fail("in-process Mongo fallback must not run"),
    )
''', '''    # This service has no org_metadata package (edde-api's in-process Mongo layer): a fallback could
    # only fail with ImportError, which the raises() below does not accept.
''')
FIXUPS["test_org_taxonomy_api_only"] = [_ORG_DB_GUARD]
DROP = {"test_edde_building": ["test_gitignore_covers_bifurcation_dir"],
        "test_edde_config": ["test_process_drawing_text_applies_overrides"]}


def port_tests(EDDE: str):
    out = []
    for name in TESTS:
        with open(os.path.join(EDDE, "tests", name + ".py"), encoding="utf-8") as fh:
            text = fh.read()
        text = rewrite_test(text)
        for old, new in FIXUPS.get(name, []):
            assert text.count(old) == 1, (name, old)
            text = text.replace(old, new)
        for fn in DROP.get(name, []):
            text = _drop_test(text, fn)
        text = (f"# Ported from edde-api tests/{name}.py (commit 808f3d7) to run against vision_engine.\n"
                f"# Re-generated by the port script; see vision_engine/PORTED.md.\n") + text
        dest = os.path.join(VISION, "tests", "test_engine_" + name[len("test_"):] + ".py")
        with open(dest, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        out.append(os.path.basename(dest))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Copy EDDE's engine into vision_engine (edde-api is only read).")
    ap.add_argument("--source", required=True, help="edde-api's root folder")
    ap.add_argument("--tests", action="store_true", help="also re-generate tests/test_engine_*.py")
    args = ap.parse_args()
    source = os.path.abspath(args.source)
    if not os.path.isdir(os.path.join(source, "discipline_engine")):
        ap.error(f"{source} is not edde-api (no discipline_engine/ in it)")
    for c in port_engine(source):
        print("engine", c)
    if args.tests:
        for t in port_tests(source):
            print("test", t)
