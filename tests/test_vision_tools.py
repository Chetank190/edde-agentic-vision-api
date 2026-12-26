import numpy as np
import pytest
from PIL import Image

from page_source import open_page
from tools import candidates, coords, layers, marks, pdf_region, tiling
from conftest import SYMBOL_CENTERS


def test_local_global_round_trip():
    region = [0.2, 0.3, 0.6, 0.5]
    local = [100, 250, 400, 900]
    g = coords.local_to_global(local, region)
    assert g == pytest.approx([0.24, 0.35, 0.36, 0.48])
    assert coords.global_to_local(g, region) == pytest.approx(local)


def test_local_box_corners_are_ordered_and_clamped():
    g = coords.local_to_global([900, 900, -100, 100], [0, 0, 1, 1])
    assert g == pytest.approx([0.0, 0.1, 0.9, 0.9])


def test_grid_regions_cover_the_page():
    regs = coords.grid_regions(3, 2, overlap=0.1)
    assert len(regs) == 6
    assert regs[0][0] == 0 and regs[-1][2] == 1 and regs[-1][3] == 1


def test_tile_respects_pixel_budget_and_dpi_cap(sheet):
    with open_page(sheet) as p:
        t = tiling.tile(p, (0, 0, 1, 1), max_px=1000)
        assert max(t.size) <= 1000 and max(t.size) >= 999
        small = tiling.tile(p, (0.1, 0.1, 0.2, 0.2), max_px=2000, max_dpi=300)
        assert small.dpi == pytest.approx(300)
        assert small.size == (250, 167) or abs(small.size[0] - 250) <= 1


def test_tile_on_rotated_page_matches_full_render(rotated_sheet):
    with open_page(rotated_sheet) as p:
        assert p.rotation == 90 and p.width == pytest.approx(400) and p.height == pytest.approx(600)
        full = np.asarray(tiling.tile(p, (0, 0, 1, 1), max_px=600, max_dpi=72).image).astype(int)
        part = np.asarray(tiling.tile(p, (0.5, 0.5, 1, 1), max_px=300, max_dpi=72).image).astype(int)
        h, w = part.shape[:2]
        crop = full[300:300 + h, 200:200 + w]
        assert np.abs(crop[: min(h, crop.shape[0]), : min(w, crop.shape[1])]
                      - part[: crop.shape[0], : crop.shape[1]]).mean() < 3


def test_raster_tile(tmp_path):
    img = Image.new("RGB", (4000, 3000), "white")
    path = str(tmp_path / "scan.png")
    img.save(path)
    with open_page(path) as p:
        t = tiling.tile(p, (0, 0, 0.5, 0.5), max_px=1000)
        assert t.size == (1000, 750)


def test_words_and_text_in_region_use_view_fractions(rotated_sheet):
    with open_page(rotated_sheet) as p:
        words = pdf_region.words_in_region(p)
        dwg = [w for w in words if w["text"] == "A-101"][0]
        # unrotated (x~0.9, y~0.97) -> rotation 90 puts it near the bottom-left in view
        cx, cy = coords.center(dwg["box"])
        assert cx < 0.2 and cy > 0.75
        assert "A-101" in pdf_region.text_in_region(p, dwg["box"])


def test_list_layers_and_hide_by_ocg(sheet):
    with open_page(sheet) as p:
        info = layers.list_layers(p)
        assert info["mode"] == "ocg"
        assert {l["name"] for l in info["layers"]} == {"A-FURN", "A-WALL"}
        shown = np.asarray(tiling.tile(p, (0.4, 0.3, 0.55, 0.45), max_px=200).image)
        hidden = np.asarray(tiling.tile(p, (0.4, 0.3, 0.55, 0.45), max_px=200,
                                        hidden_layers=["FURN"]).image)
        assert (shown[..., 0] > 200).all() is not True
        assert hidden.mean() > shown.mean() + 50  # red box gone
        restored = np.asarray(tiling.tile(p, (0.4, 0.3, 0.55, 0.45), max_px=200).image)
        assert np.abs(restored.astype(int) - shown.astype(int)).mean() < 1


def test_redraw_keeps_only_matching_layers(sheet):
    with open_page(sheet) as p:
        doc = layers.redraw(p, keep_layers=["WALL"])
        kept = doc[0].get_drawings()
        doc.close()
        assert len(kept) == 2


def test_vectors_in_region_filters_by_layer(sheet):
    with open_page(sheet) as p:
        walls = pdf_region.vectors_in_region(p, layers=["WALL"])
        assert len(walls) == 2 and all(v["layer"] == "A-WALL" for v in walls)


def test_vector_clusters_find_the_five_symbols(sheet):
    with open_page(sheet) as p:
        cands = candidates.vector_clusters(p, region=(0.1, 0.65, 0.65, 0.85))
        assert len(cands) == 5
        example = cands[0].box
        same = candidates.similar_to(cands, example)
        assert len(same) == 4


def test_similar_paths_ignore_big_paths_under_the_example(sheet):
    with open_page(sheet) as p:
        cx, cy = SYMBOL_CENTERS[0]
        ex = [(cx - 7) / 600, (cy - 7) / 400, (cx + 7) / 600, (cy + 7) / 400]
        found = candidates.similar_paths(p, ex)
        assert len(found) == 4
        merged = candidates.merge(found, candidates.similar_paths(p, ex))
        assert len(merged) == 4 and [c.id for c in merged] == [1, 2, 3, 4]


def test_template_matches_find_the_symbols(sheet):
    with open_page(sheet) as p:
        cx, cy = SYMBOL_CENTERS[0]
        ex = [(cx - 8) / 600, (cy - 8) / 400, (cx + 8) / 600, (cy + 8) / 400]
        hits = candidates.template_matches(p, ex, dpi=144, threshold=0.8)
        assert len(hits) == 4


def test_marks_render_badges_inside_tile(sheet):
    with open_page(sheet) as p:
        ms = marks.MarkSet()
        cx, cy = SYMBOL_CENTERS[2]
        ms.add("FB", [(cx - 8) / 600, (cy - 8) / 400, (cx + 8) / 600, (cy + 8) / 400])
        ms.add("FB", [0.9, 0.9, 0.95, 0.95])
        assert ms.counts() == {"FB": 2}
        plain = tiling.tile(p, (0, 0.5, 1, 1), max_px=600)
        badged = marks.view_marks(p, ms, (0, 0.5, 1, 1), max_px=600)
        diff = np.abs(np.asarray(badged.image).astype(int) - np.asarray(plain.image).astype(int))
        assert diff.sum() > 0
        assert ms.remove([1]) == 1 and ms.counts() == {"FB": 1}
