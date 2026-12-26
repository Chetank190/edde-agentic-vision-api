"""edde-vision's own copy of EDDE's discipline / building engine (``vision_engine``, learning/27)."""
import os

import pytest

import config


def test_the_engine_rules_load_from_any_working_directory(tmp_path, monkeypatch):
    """EDDE's rules spec path is relative to the working directory (``lib/...``), so a run started
    anywhere but edde-api's root lost the locked rules (every sheet ``classification_error``)."""
    from vision_engine.rules import load_rules

    monkeypatch.chdir(tmp_path)
    spec = load_rules()
    assert spec.get("rules"), "the locked rules spec was not read"


def test_classification_runs_on_edde_visions_own_engine():
    from extract import classification as cls_mod

    engine = cls_mod.load_engine()
    assert engine.ready, engine.error
    assert type(engine.classifier).__module__ == "vision_engine.classify"
    assert os.path.normcase(cls_mod.KEYWORDS_CSV) == os.path.normcase(
        os.path.join(config.VISION_ROOT, "lib", "keywords.csv"))


def test_edde_visions_code_does_not_import_edde_apis_engine():
    """edde-vision's code imports vision_engine, never EDDE's discipline_engine (the copied EDDE modules
    too: tests/test_standalone.py)."""
    offenders = []
    for folder in ("extract", "agent", "scripts", "bench"):
        for root, _dirs, files in os.walk(os.path.join(config.VISION_ROOT, folder)):
            for name in files:
                if not name.endswith(".py"):
                    continue
                path = os.path.join(root, name)
                with open(path, encoding="utf-8") as fh:
                    for no, line in enumerate(fh, 1):
                        s = line.strip()
                        if s.startswith(("from discipline_engine", "import discipline_engine",
                                         "from classify import")):
                            offenders.append(f"{os.path.relpath(path, config.VISION_ROOT)}:{no}: {s}")
    assert not offenders, offenders
