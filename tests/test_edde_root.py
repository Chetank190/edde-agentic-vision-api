"""edde_root: an old run's paths after the move out of edde-api (finding edde-api itself is gone: standalone)."""

import os

import pytest

import config
from edde_root import legacy_alias, relocate


@pytest.mark.parametrize("sep", ["\\", "/"])
def test_relocate_old_run_path(tmp_path, sep):
    vision = tmp_path / "edde-agentic-vision-api"
    target = vision / "runs" / "SO-1" / "a b.pdf"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"%PDF")
    old = sep.join(["D:", "BaseLINE CAD Services", "edde-api", "edde-vision", "runs", "SO-1", "a b.pdf"])
    assert relocate(old, str(vision)) == str(target)


def test_relocate_case_insensitive_prefix(tmp_path):
    vision = tmp_path / "v"
    (vision / "x").mkdir(parents=True)
    (vision / "x" / "f.tif").write_bytes(b"II")
    assert relocate(r"D:\Work\EDDE-API\Edde-Vision\x\f.tif", str(vision)) == str(vision / "x" / "f.tif")


def test_relocate_keeps_existing_and_foreign_paths(tmp_path):
    here = tmp_path / "edde-api" / "edde-vision" / "f.pdf"
    here.parent.mkdir(parents=True)
    here.write_bytes(b"%PDF")
    other = tmp_path / "v"
    other.mkdir()
    assert relocate(str(here), str(other)) == str(here)  # still there: unchanged
    assert relocate(r"D:\clients\SO-1\f.pdf", str(other)) == r"D:\clients\SO-1\f.pdf"
    assert relocate("", str(other)) == ""


def test_relocate_missing_both_sides_unchanged(tmp_path):
    old = r"D:\x\edde-api\edde-vision\runs\gone.pdf"
    assert relocate(old, str(tmp_path)) == old


def test_relocate_does_not_match_lookalike_folder(tmp_path):
    (tmp_path / "f.pdf").write_bytes(b"%PDF")
    old = r"D:\x\edde-api\edde-vision-old\f.pdf"
    assert relocate(old, str(tmp_path)) == old


def test_legacy_alias(tmp_path):
    edde = str(tmp_path / "edde-api")
    vision = str(tmp_path / "edde-agentic-vision-api")
    inside = os.path.join(vision, "runs", "a.pdf")
    assert legacy_alias(inside, edde, vision) == os.path.join(edde, "edde-vision", "runs", "a.pdf")
    assert legacy_alias(os.path.join(str(tmp_path), "client", "a.pdf"), edde, vision) is None
    assert legacy_alias("", edde, vision) is None


def test_legacy_alias_none_in_old_layout(tmp_path):
    edde = str(tmp_path / "edde-api")
    vision = os.path.join(edde, "edde-vision")
    assert legacy_alias(os.path.join(vision, "runs", "a.pdf"), edde, vision) is None


def test_docintel_cache_found_under_old_path(tmp_path, monkeypatch):
    """A run cached in the old layout keeps answering from its cache after the move (no Azure)."""
    from extract import classification as cls_mod

    edde = tmp_path / "edde-api"
    vision = tmp_path / "edde-agentic-vision-api"
    page = vision / "runs" / "SO-1" / "p.tif"
    page.parent.mkdir(parents=True)
    page.write_bytes(b"II*")
    monkeypatch.setattr(config, "LEGACY_EDDE_ROOT", str(edde))
    monkeypatch.setattr(config, "VISION_ROOT", str(vision))
    cache_dir = tmp_path / "cache"
    cls_mod.configure_docintel(str(cache_dir), live=False)
    try:
        old_path = os.path.join(str(edde), "edde-vision", "runs", "SO-1", "p.tif")
        old_cache = cls_mod._docintel_cache_file(old_path)
        os.makedirs(os.path.dirname(old_cache), exist_ok=True)
        with open(old_cache, "w", encoding="utf-8") as fh:
            fh.write("BLOCK 19")
        assert cls_mod.docintel_text(str(page)) == ("BLOCK 19", "cache")
    finally:
        cls_mod.configure_docintel(None, live=True)


def test_docintel_new_path_cache_preferred(tmp_path, monkeypatch):
    from extract import classification as cls_mod

    vision = tmp_path / "v"
    page = vision / "p.tif"
    page.parent.mkdir(parents=True)
    page.write_bytes(b"II*")
    monkeypatch.setattr(config, "LEGACY_EDDE_ROOT", str(tmp_path / "edde-api"))
    monkeypatch.setattr(config, "VISION_ROOT", str(vision))
    cls_mod.configure_docintel(str(tmp_path / "cache"), live=False)
    try:
        for p, text in ((str(page), "new"), (os.path.join(str(tmp_path), "edde-api", "edde-vision", "p.tif"), "old")):
            f = cls_mod._docintel_cache_file(p)
            os.makedirs(os.path.dirname(f), exist_ok=True)
            with open(f, "w", encoding="utf-8") as fh:
                fh.write(text)
        assert cls_mod.docintel_text(str(page))[0] == "new"
    finally:
        cls_mod.configure_docintel(None, live=True)


def test_reclean_manifest_optional(tmp_path, capsys):
    from extract import run_extract

    labels = {}
    assert run_extract.add_manifest_labels(labels, str(tmp_path / "absent.csv")) is False
    assert labels == {}
    m = tmp_path / "manifest.csv"
    m.write_text("uid,label_document_number,label_title\nX-1,A-101,PLAN\n", encoding="utf-8")
    keep = {"X-0": {"uid": "X-0"}}
    assert run_extract.add_manifest_labels(keep, str(m)) is True
    assert keep["X-1"]["fields"] == {"document_number": "A-101", "title": "PLAN"}


def test_docintel_text_follows_the_file_to_another_folder(tmp_path, monkeypatch):
    """The cache was keyed on the file's absolute path: a job folder copied or moved (a test copy, another
    machine) lost every OCR text, and with the pass on paid for it again. A text is kept under the file's content,
    so the same file anywhere answers from it."""
    from extract import classification as cls_mod

    monkeypatch.setattr(config, "LEGACY_EDDE_ROOT", str(tmp_path / "edde-api"))
    monkeypatch.setattr(config, "VISION_ROOT", str(tmp_path / "v"))
    a = tmp_path / "job" / "p.tif"; a.parent.mkdir(parents=True); a.write_bytes(b"II* scan bytes")
    b = tmp_path / "copy" / "p.tif"; b.parent.mkdir(parents=True); b.write_bytes(b"II* scan bytes")
    calls = []
    cls_mod.configure_docintel(str(tmp_path / "cache"), live=True)
    try:
        assert cls_mod.docintel_text(str(a), call=lambda p: calls.append(p) or "OTTAWA GENERAL HOSPITAL")[1] == "sent"
        cls_mod.configure_docintel(str(tmp_path / "cache"), live=False)
        assert cls_mod.docintel_text(str(b)) == ("OTTAWA GENERAL HOSPITAL", "cache")
        assert len(calls) == 1
    finally:
        cls_mod.configure_docintel(None, live=True)


def test_a_text_cached_under_its_old_path_is_kept_by_content_too(tmp_path, monkeypatch):
    from extract import classification as cls_mod

    monkeypatch.setattr(config, "LEGACY_EDDE_ROOT", str(tmp_path / "edde-api"))
    monkeypatch.setattr(config, "VISION_ROOT", str(tmp_path / "v"))
    a = tmp_path / "job" / "p.tif"; a.parent.mkdir(parents=True); a.write_bytes(b"II* scan")
    b = tmp_path / "copy" / "p.tif"; b.parent.mkdir(parents=True); b.write_bytes(b"II* scan")
    cls_mod.configure_docintel(str(tmp_path / "cache"), live=False)
    try:
        old = cls_mod._docintel_cache_file(str(a))
        os.makedirs(os.path.dirname(old), exist_ok=True)
        with open(old, "w", encoding="utf-8") as fh:
            fh.write("BLOCK 19")
        assert cls_mod.docintel_text(str(a)) == ("BLOCK 19", "cache")
        cls_mod.configure_docintel(str(tmp_path / "cache"), live=False)  # a later process
        assert cls_mod.docintel_text(str(b)) == ("BLOCK 19", "cache")
    finally:
        cls_mod.configure_docintel(None, live=True)
