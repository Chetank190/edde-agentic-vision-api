"""A wall drawn as a plain straight line counts in a view's frame (model3d/views.py, 2026-12-23, learning/49).

PyMuPDF takes a straight line's rectangle (no width or no height) for empty: ``a | line`` leaves ``a`` as it was and
``line.intersects(a)`` is False. HPHA-06816's Level 7 lost its west room (drawn in plain lines on A-WALL) from its
frame and its model, and HPHA-06815's Level 6 the thin-lined parts of its floor."""
import fitz

from model3d import views as V


def test_a_wall_lines_rectangle_is_in_its_clusters_box():
    room = fitz.Rect(100, 100, 200, 200)                     # a filled wall: a rectangle with area
    line = fitz.Rect(40, 150, 100, 150)                      # a plain wall line touching it, no height
    box = V._largest_cluster([room, line], gap=5)
    assert box.x0 == 40 and box.x1 == 200 and box.y0 == 100 and box.y1 == 200


def test_a_wall_line_reaching_past_the_border_keeps_its_place_in_the_frame():
    frame = fitz.Rect(0, 0, 400, 300)
    border = fitz.Rect(50, 20, 380, 290)                    # the view's border: the title inside it
    label = fitz.Rect(60, 260, 160, 280)
    facade = fitz.Rect(30, 100, 30, 200)                    # a facade line 20 pt outside the border, reaching in
    reach_in = fitz.Rect(30, 120, 70, 120)                  # ... joined by a wall line that crosses the border
    cut = V._within_border(frame, label, [border], walls=[facade, reach_in])
    assert cut.x0 <= 30                                      # the facade is kept


def make_one_plan_sheet(path):
    """A sheet with one plan titled only in its title block (as HPHA-06816): a filled-wall wing on the right and a
    wing drawn in plain wall lines on the left, touching it."""
    doc = fitz.open()
    page = doc.new_page(width=1000, height=700)
    wall = doc.add_ocg("A-WALL", on=True)
    for r in (fitz.Rect(450, 100, 700, 110), fitz.Rect(450, 400, 700, 410), fitz.Rect(450, 100, 460, 410),
              fitz.Rect(690, 100, 700, 410)):
        page.draw_rect(r, color=(0.5, 0.5, 0.5), fill=(0.7, 0.7, 0.7), width=0.5, oc=wall)
    for a, b in (((120, 200), (450, 200)), ((120, 210), (450, 210)), ((120, 200), (120, 390)), ((130, 210), (130, 380)),
                 ((120, 390), (450, 390)), ((130, 380), (450, 380))):
        page.draw_line(fitz.Point(*a), fitz.Point(*b), color=(0, 0, 0), width=0.5, oc=wall)
    page.draw_line(fitz.Point(820, 20), fitz.Point(820, 680), color=(0, 0, 0), width=1)    # the title block's edge
    page.insert_text(fitz.Point(835, 500), "LEVEL 7 FLOOR PLAN", fontsize=11)   # in its own cell, as HPHA's
    page.insert_text(fitz.Point(835, 590), "SCALE:", fontsize=7)
    page.insert_text(fitz.Point(875, 590), '1/8" = 1\'-0"', fontsize=7)
    doc.save(path)
    return path


def test_a_one_plan_sheets_frame_holds_its_plain_line_walls(tmp_path):
    from page_source import open_page
    with open_page(make_one_plan_sheet(str(tmp_path / "L7.pdf")), 0) as page:
        (v,) = V.find_views(page)
        x0, y0, x1, y1 = page.frac_to_view(v.region)
    assert v.region_source == "sheet title block"
    assert x0 <= 120 and x1 >= 700 and y0 <= 100 and y1 >= 410
