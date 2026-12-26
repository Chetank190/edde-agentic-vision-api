"""A scan's text found by its connected components and kept out of its walls (scripts/scan_walls_spike.py,
learning/49: Fletcher and Kasturi 1988, Tombre et al. 2002)."""
import os
import sys

import cv2
import fitz
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
DPI = 100
NOTES = ("CONTRACTOR SHALL CHECK ALL DIMENSIONS ON THE WORK AND REPORT ANY DISCREPANCY TO THE CONSULTANT BEFORE "
         "PROCEEDING. ") * 20


def _scan(tmp_path):
    """A page as a scan renders it at 100 dpi: a room's walls (two lines 9 pt apart) and a block of 5 pt notes
    (at 100 dpi their lines pair up as walls, as GEN-07594's did)."""
    from scan_walls_spike import render
    path = str(tmp_path / "scan.pdf")
    doc = fitz.open()
    page = doc.new_page(width=900, height=650)
    page.draw_rect(fitz.Rect(40, 40, 400, 300), width=1.5)
    page.draw_rect(fitz.Rect(49, 49, 391, 291), width=1.5)
    page.insert_textbox(fitz.Rect(430, 40, 880, 620), NOTES, fontsize=5)
    doc.save(path)
    grey = render(path, DPI)
    return grey, int(420 / 900 * grey.shape[1])


def test_the_text_is_masked_and_the_walls_are_not(tmp_path):
    from scan_walls_spike import text_mask
    grey, cut = _scan(tmp_path)
    mask = text_mask(grey, DPI)
    ink = grey < 128
    assert (mask[:, cut:][ink[:, cut:]] > 0).mean() > 0.95      # the notes' ink
    assert (mask[:, :cut][ink[:, :cut]] > 0).mean() < 0.02      # the room's walls


def test_the_notes_no_longer_make_walls(tmp_path):
    from scan_walls_spike import walls_by_segments
    grey, cut = _scan(tmp_path)
    mm_per_px = 25.4 / DPI * 96
    before, _ = walls_by_segments(grey, mm_per_px)
    after, st = walls_by_segments(grey, mm_per_px, mask_text=True, dpi=DPI)
    assert (before[:, cut:] > 0).sum() > 1000                  # without the mask the notes pair up as walls
    assert (after[:, cut:] > 0).sum() == 0
    assert (after[:, :cut] > 0).sum() == (before[:, :cut] > 0).sum() > 0   # the room's walls stay as they were
    assert st["text_px"] > 0


def test_the_walls_found_leave_the_room_inside_them_empty(tmp_path):
    from scan_walls_spike import walls_by_segments
    grey, cut = _scan(tmp_path)
    found, _ = walls_by_segments(grey, 25.4 / DPI * 96)
    h, w = grey.shape
    inside = found[int(0.15 * h):int(0.35 * h), int(0.12 * w):int(0.35 * w)]   # the middle of the room
    assert (inside > 0).mean() < 0.01


def test_a_wall_beside_a_label_keeps_its_ink(tmp_path):
    from scan_walls_spike import render, text_mask
    path = str(tmp_path / "tag.pdf")
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    page.draw_line(fitz.Point(50, 100), fitz.Point(550, 100), width=1.5)       # a wall line...
    page.insert_text(fitz.Point(60, 98), "OFFICE 2-104", fontsize=6)            # ...with a room label right on it
    doc.save(path)
    grey = render(path, DPI)
    wall = grey[int(100 / 400 * grey.shape[0]) - 1:int(100 / 400 * grey.shape[0]) + 2, :] < 128
    erase = text_mask(grey, DPI, grow=False)
    assert (erase[int(100 / 400 * grey.shape[0]) - 1:int(100 / 400 * grey.shape[0]) + 2, :][wall] > 0).mean() < 0.05
