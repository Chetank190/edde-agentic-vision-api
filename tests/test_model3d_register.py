"""Where one set of walls lands on another (model3d/register.py)."""
import pytest
from shapely import affinity
from shapely.geometry import box

from model3d.register import land

RING = box(0, 0, 12, 6).difference(box(0.3, 0.3, 11.7, 5.7)).union(box(5, 0, 5.3, 6))


def test_walls_land_on_themselves_moved_and_the_shift_is_found():
    share, shift = land(RING, affinity.translate(RING, 30.2, -11.7))
    assert share == pytest.approx(1.0, abs=0.02)
    assert shift == pytest.approx((30.2, -11.7), abs=0.1)


def test_a_rooms_inside_is_not_wall():
    # a solid block the size of the building: only its edge and the middle wall land on the ring's walls
    share, _ = land(box(0, 0, 12, 6), RING)
    assert share < 0.35          # its walls' share; the block filled would land almost whole
    assert land(RING, box(0, 0, 1, 1).difference(box(0, 0, 1, 1)))[0] == 0.0
