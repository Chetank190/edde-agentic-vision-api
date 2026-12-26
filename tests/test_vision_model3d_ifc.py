"""2D -> 3D as IFC (model3d/ifc_export.py, 2026-12-22, learning/45): a file a facility system can load."""
import json
import os

import pytest
from shapely.geometry import Polygon, box

from test_vision_model3d_detail import make_rooms_sheet

ifcopenshell = pytest.importorskip("ifcopenshell")


def _storey_file(tmp_path):
    from model3d.ifc_export import write_ifc
    walls = [box(0, 0, 8000, 200), box(0, 4800, 8000, 5000), box(0, 200, 200, 4800), box(7800, 200, 8000, 4800),
             Polygon([(3900, 200), (4100, 200), (4100, 4800), (3900, 4800)], holes=[])]
    rooms = [(box(200, 200, 3900, 4800), "2NU101", "OFFICE", 17.02), (box(4100, 200, 7800, 4800), "", "", 17.02)]
    doors = [{"leaf": box(4000, 2000, 4050, 2900), "width_mm": 900, "fire_separation": True, "how_found": "leaf"}]
    path = str(tmp_path / "model.ifc")
    counts = write_ifc(path, walls_mm=walls, wall_height_m=3.0, rooms=rooms, doors=doors, door_height_m=2.134,
                       origin_m=(0.0, 0.0), project="UHN-000026", storey="Level 2",
                       source={"sheet": "UHN-000026", "view": "FLOOR PLAN - LEVEL 2", "scale": "1:50", "grade": "Medium"})
    return path, counts


def test_the_ifc_has_the_storey_its_walls_rooms_and_doors(tmp_path):
    path, counts = _storey_file(tmp_path)
    assert counts == {"walls": 5, "spaces": 2, "doors": 1}
    f = ifcopenshell.open(path)
    assert f.schema == "IFC4"
    assert [s.Name for s in f.by_type("IfcBuildingStorey")] == ["Level 2"]
    spaces = {s.Name: s for s in f.by_type("IfcSpace")}
    assert spaces["2NU101"].LongName == "OFFICE"
    door = f.by_type("IfcDoor")[0]
    assert abs(door.OverallWidth - 0.9) < 1e-6 and abs(door.OverallHeight - 2.134) < 1e-6


def test_a_room_carries_its_measured_area_and_says_how_it_was_measured(tmp_path):
    import ifcopenshell.util.element as ue
    path, _ = _storey_file(tmp_path)
    f = ifcopenshell.open(path)
    office = next(s for s in f.by_type("IfcSpace") if s.Name == "2NU101")
    psets = ue.get_psets(office)
    assert abs(psets["Qto_SpaceBaseQuantities"]["NetFloorArea"] - 17.02) < 1e-6
    src = ue.get_psets(f.by_type("IfcBuildingStorey")[0])["BaseLINE_Source"]
    assert src["Sheet"] == "UHN-000026" and src["Scale"] == "1:50" and src["Grade"] == "Medium"
    assert "measured on the drawing" in src["Measurements"]
    fire = ue.get_psets(f.by_type("IfcDoor")[0])["BaseLINE_Door"]
    assert fire["InFireSeparation"] is True and fire["HowFound"] == "leaf"


def test_every_element_of_the_ifc_has_geometry_that_builds(tmp_path):
    import ifcopenshell.geom
    path, _ = _storey_file(tmp_path)
    f = ifcopenshell.open(path)
    settings = ifcopenshell.geom.settings()
    for el in f.by_type("IfcWall") + f.by_type("IfcSpace") + f.by_type("IfcDoor"):
        shape = ifcopenshell.geom.create_shape(settings, el)
        assert len(shape.geometry.verts) > 0
    # walls stand 3 m: the first wall's vertices reach z = 3.0
    w = ifcopenshell.geom.create_shape(settings, f.by_type("IfcWall")[0])
    assert abs(max(w.geometry.verts[2::3]) - 3.0) < 1e-6


def test_a_build_writes_model_ifc_beside_the_glb(tmp_path):
    from model3d.build_model import main as build_main
    pdf = make_rooms_sheet(str(tmp_path / "rooms.pdf"))
    out = tmp_path / "3d"
    assert build_main([pdf, "--box", "0.05", "0.05", "0.95", "0.7", "--printed-scale", "1:50", "--out", str(out)]) == 0
    f = ifcopenshell.open(str(out / "model.ifc"))
    assert {(s.Name, s.LongName) for s in f.by_type("IfcSpace")} >= {("2NU101", "OFFICE"), ("2NU102", "STORAGE")}
    assert len(f.by_type("IfcDoor")) == 1
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["ifc"] == {"file": "model.ifc", "walls": len(f.by_type("IfcWall")), "spaces": 2, "doors": 1,
                          "ids": {"met": 6, "of": 6, "failed": []}}  # our IDS, checked after every build


@pytest.mark.parametrize("title,storey", [
    ("FLOOR PLAN - LEVEL 2", "Level 2"), ("LEVEL 1 DEMOLITION PLAN - EAST WING", "Level 1"),
    ("BASEMENT FLOOR PLAN - EAST WING", "Basement"), ("1ST FLOOR DEMOLITION PLAN - BUNKER 2", "1st Floor"),
    ("GROUND FLOOR DEMO PLAN: SLAB/WALL DEMOLITION", "Ground Floor"), ("PARTIAL PLAN: ROOF", "Roof"),
    ("ETHOS A1-938 - PHASE 1 HOARDING PLAN", ""),
])
def test_the_storey_is_read_from_the_view_title(title, storey):
    from model3d.ifc_export import storey_from_title
    assert storey_from_title(title) == storey


# HPHA-06812 Level 3, wall piece 37 in mm (74 points, a valid ring of 2.45 m2): the geometry kernel refused it, and a
# room and another piece there (2026-12-22)
HPHA_06812_PIECE_37 = [
    (9309.613, 56384.952), (7607.813, 56384.952), (7607.813, 56609.488), (7607.813, 56799.476),
    (7607.813, 56937.654), (7607.813, 57153.046), (7470.651, 57153.046), (7470.651, 56937.654),
    (7470.651, 56936.637), (6075.685, 56936.637), (6075.685, 56937.654), (6075.685, 58400.693),
    (6564.379, 58400.693), (6701.54, 58400.693), (6701.54, 59581.284), (6701.54, 59717.429),
    (6564.379, 59717.429), (6075.685, 59717.429), (6075.685, 61179.45), (6075.685, 61179.458),
    (7470.651, 61179.458), (7470.651, 61179.45), (7470.651, 58298.08), (7607.813, 58298.08),
    (7607.813, 61179.45), (7607.813, 61316.62), (7607.813, 61733.173), (9309.613, 61733.173),
    (9309.613, 61870.335), (7470.651, 61870.335), (7468.617, 61870.335), (7468.617, 61733.173),
    (7470.651, 61733.173), (7470.651, 61316.62), (7470.651, 61316.612), (6075.685, 61316.612),
    (6075.685, 61316.62), (6075.685, 61736.224), (6075.685, 61872.369), (6074.668, 61872.369),
    (5938.523, 61872.369), (5758.689, 61872.369), (5758.689, 61736.224), (5938.523, 61736.224),
    (5938.523, 61316.62), (5938.523, 61300.356), (5938.523, 61179.45), (5938.523, 59581.284),
    (5939.54, 59581.284), (6075.685, 59581.284), (6564.379, 59581.284), (6564.379, 58537.854),
    (6075.685, 58537.854), (5938.523, 58537.854), (5938.523, 58400.693), (5938.523, 56937.654),
    (5938.523, 56799.476), (5938.523, 56384.952), (5793.234, 56384.952), (5793.234, 56248.807),
    (5938.523, 56248.807), (6074.668, 56248.807), (6075.685, 56248.807), (6075.685, 56384.952),
    (6075.685, 56799.476), (6075.685, 56800.493), (7470.651, 56800.493), (7470.651, 56799.476),
    (7470.651, 56609.488), (7470.651, 56384.952), (7470.651, 56248.807), (7471.668, 56248.807),
    (7607.813, 56248.807), (9309.613, 56248.807)]


def test_a_wall_piece_the_kernel_refused_builds_once_its_ring_is_tidied(tmp_path):
    # simplified by 1 mm (no area lost on HPHA-06812's 52 pieces), made valid and turned counter-clockwise
    import ifcopenshell.geom
    from model3d.ifc_export import write_ifc
    poly = Polygon(HPHA_06812_PIECE_37)
    path = str(tmp_path / "m.ifc")
    write_ifc(path, walls_mm=[poly], wall_height_m=3.0, rooms=[(poly, "1", "ROOM", 2.447)])
    f = ifcopenshell.open(path)
    s = ifcopenshell.geom.settings()
    for el in f.by_type("IfcWall") + f.by_type("IfcSpace"):
        assert len(ifcopenshell.geom.create_shape(s, el).geometry.verts) > 0


def test_a_wall_piece_whose_holes_touch_builds_once_opened_by_half_a_millimetre(tmp_path):
    # HPHA-06917 (1:256): one piece of 791 points and 37 holes, valid to shapely, refused by the geometry kernel at
    # any simplification (1 of 7,461 elements over the 94 models, 2026-12-22). Opened by 0.5 mm (no area lost) it
    # builds: parts that touch at a point are apart
    import ifcopenshell.geom
    from shapely import wkt
    from model3d.ifc_export import write_ifc
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "fixtures", "hpha06917_wall_piece_37_holes.wkt"), encoding="utf-8") as fh:
        poly = wkt.loads(fh.read())
    path = str(tmp_path / "m.ifc")
    write_ifc(path, walls_mm=[poly], wall_height_m=3.0)
    f = ifcopenshell.open(path)
    s = ifcopenshell.geom.settings()
    for el in f.by_type("IfcWall"):
        assert len(ifcopenshell.geom.create_shape(s, el).geometry.verts) > 0


# --- the model checked against a written list of what it promises (buildingSMART IDS 1.0, ifctester; learning/45) ---

def test_our_requirements_file_is_a_valid_ids():
    from ifctester import ids
    from model3d.ifc_check import OUR_IDS
    spec = ids.open(OUR_IDS, validate=True)  # against the IDS 1.0 schema
    names = [s.name for s in spec.specifications]
    assert len(names) >= 5 and len(set(names)) == len(names)


def test_a_model_we_write_meets_every_requirement_of_our_ids(tmp_path):
    from model3d.ifc_check import check_ifc
    path, _ = _storey_file(tmp_path)
    res = check_ifc(path)
    assert res["failed"] == [] and res["passed"] == res["specifications"] >= 5


def test_a_model_without_rooms_or_doors_still_meets_them(tmp_path):
    # a plan with walls only (most of the 94 have doors, 19 have no rooms): rooms and doors are checked when present
    from model3d.ifc_check import check_ifc
    from model3d.ifc_export import write_ifc
    path = str(tmp_path / "walls.ifc")
    write_ifc(path, walls_mm=[box(0, 0, 8000, 200)], wall_height_m=3.0, storey="Level 1",
              source={"sheet": "X-1", "scale": "1:100", "grade": "Medium"})
    assert check_ifc(path)["failed"] == []


def test_a_door_without_its_width_or_a_room_without_its_area_is_named(tmp_path):
    import ifcopenshell.api
    from model3d.ifc_check import check_ifc
    path, _ = _storey_file(tmp_path)
    f = ifcopenshell.open(path)
    f.by_type("IfcDoor")[0].OverallWidth = None
    office = next(s for s in f.by_type("IfcSpace") if s.Name == "2NU101")
    qto = next(r.RelatingPropertyDefinition for r in office.IsDefinedBy
               if r.is_a("IfcRelDefinesByProperties") and r.RelatingPropertyDefinition.Name == "Qto_SpaceBaseQuantities")
    ifcopenshell.api.run("pset.remove_pset", f, product=office, pset=qto)
    f.write(path)
    res = check_ifc(path)
    failed = {x["name"]: x for x in res["failed"]}
    assert len(failed) == 2 and res["passed"] == res["specifications"] - 2
    door = next(v for k, v in failed.items() if "door" in k.lower())
    room = next(v for k, v in failed.items() if "room" in k.lower())
    assert door["failing"] == 1 and room["failing"] == 1 and "2NU101" in room["examples"][0]


def test_a_client_ids_can_be_checked_from_the_command_line(tmp_path, capsys):
    # a facility team's own requirements: here, every door must say its fire rating (ours never does)
    from ifctester import ids
    from model3d.ifc_check import main
    path, _ = _storey_file(tmp_path)
    theirs = ids.Ids(title="Client FM handover")
    spec = ids.Specification(name="Doors carry a fire rating", ifcVersion=["IFC4"])
    spec.applicability.append(ids.Entity(name="IFCDOOR"))
    spec.requirements.append(ids.Property(propertySet="Pset_DoorCommon", baseName="FireRating", cardinality="required"))
    theirs.specifications.append(spec)
    client = str(tmp_path / "client.ids")
    theirs.to_xml(client)
    out = tmp_path / "check.json"
    assert main([path, "--ids", client, "--json", str(out)]) == 1  # a failure: exit code 1
    res = json.loads(out.read_text(encoding="utf-8"))[0]
    assert res["failed"][0]["name"] == "Doors carry a fire rating" and res["passed"] == 0
    assert "Doors carry a fire rating" in capsys.readouterr().out


# --- several storeys, each at its height and place (write_building_ifc, model3d/stack.py, learning/46) ---

def _two_storeys(tmp_path):
    from model3d.ifc_export import write_building_ifc
    room = box(200, 200, 3900, 4800)
    walls = [box(0, 0, 8000, 200), box(0, 4800, 8000, 5000)]
    storeys = [
        {"name": "Level 3", "walls_mm": walls, "wall_height_m": 3.5052, "rooms": [(room, "301", "OFFICE", 17.02)],
         "doors": [], "origin_m": (0.0, 0.0), "elevation_m": 7.0104, "offset_m": (0.0, 0.0),
         "source": {"sheet": "A-103", "scale": "1:96", "grade": "Medium"}},
        {"name": "Level 6", "walls_mm": walls, "wall_height_m": 4.0640, "rooms": [], "doors": [],
         "origin_m": (0.0, 0.0), "elevation_m": 17.7419, "offset_m": (2.5, -1.0),
         "source": {"sheet": "A-106", "scale": "1:96", "grade": "Medium", "placement": "grid lines 1, 2, A, B"}},
    ]
    path = str(tmp_path / "building.ifc")
    counts = write_building_ifc(path, project="HPHA", storeys=storeys, building="HPHA")
    return path, counts


def test_a_building_ifc_holds_each_storey_at_its_printed_elevation(tmp_path):
    import ifcopenshell.util.element as ue
    path, counts = _two_storeys(tmp_path)
    assert counts == {"storeys": 2, "walls": 4, "spaces": 1, "doors": 0}
    f = ifcopenshell.open(path)
    st = {s.Name: s for s in f.by_type("IfcBuildingStorey")}
    assert st["Level 3"].Elevation == pytest.approx(7.0104) and st["Level 6"].Elevation == pytest.approx(17.7419)
    assert ue.get_psets(st["Level 6"])["BaseLINE_Source"]["Placement"] == "grid lines 1, 2, A, B"
    assert {s.Name for s in f.by_type("IfcBuilding")} == {"HPHA"}


def test_each_storeys_walls_stand_on_its_floor_and_at_its_place(tmp_path):
    import ifcopenshell.geom
    import ifcopenshell.util.element as ue
    path, _ = _two_storeys(tmp_path)
    f = ifcopenshell.open(path)
    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    for w in f.by_type("IfcWall"):
        v = ifcopenshell.geom.create_shape(s, w).geometry.verts
        xs, zs = v[0::3], v[2::3]
        level = ue.get_container(w).Name
        if level == "Level 3":
            assert min(zs) == pytest.approx(7.0104, abs=1e-4) and max(zs) == pytest.approx(7.0104 + 3.5052, abs=1e-4)
            assert min(xs) == pytest.approx(0.0, abs=1e-3)
        else:
            assert min(zs) == pytest.approx(17.7419, abs=1e-4) and max(zs) == pytest.approx(17.7419 + 4.064, abs=1e-4)
            assert min(xs) == pytest.approx(2.5, abs=1e-3)


def test_a_building_ifc_meets_our_ids_too(tmp_path):
    from model3d.ifc_check import check_ifc
    path, _ = _two_storeys(tmp_path)
    assert check_ifc(path)["failed"] == []
