"""A 3D model as IFC4 (``model.ifc``), the open building-model format facility systems load (2026-12-22).

The ``.glb`` is for looking at; a maintenance or space-management system (CMMS / CAFM) imports IFC or COBie.
One storey (named from the view's title, ``storey_from_title``; its Elevation from the job's level marks when
they are printed, ``model3d/levels.py``) holds what the model already has:

* the walls, each merged piece of the footprint an ``IfcWall`` extruded to the wall height;
* the rooms, each an ``IfcSpace``: Name the printed room number, LongName the printed name, its net floor area
  and perimeter in ``Qto_SpaceBaseQuantities`` (measured on the drawing at its scale, not surveyed);
* the doors, each an ``IfcDoor`` (OverallWidth, OverallHeight; its leaf as the body) with ``BaseLINE_Door``:
  whether it stands in a fire separation the legend draws and how its swing side was found.

The storey carries ``BaseLINE_Source``: the sheet, the view, the scale, the model's grade and that every size is
measured on the drawing. Coordinates are metres about the same origin as the ``.glb``, so the two line up.
Written with IfcOpenShell (LGPL-3.0, a pip wheel, pure Python to use; https://ifcopenshell.org) through its
``ifcopenshell.api`` and ``ShapeBuilder``. ``ifcopenshell`` is imported only when a file is written.
``write_building_ifc`` writes several storeys, each at its height and place: the stacked building of
``model3d/stack.py`` (learning/46).
"""
import re
from typing import Dict, Optional, Sequence, Tuple

_STOREY = [
    (re.compile(r"\bLEVEL\s+([A-Z]?\d{1,2}[A-Z]?|[A-Z])\b", re.I), lambda m: f"Level {m.group(1).upper()}"),
    (re.compile(r"\b(\d{1,2})(ST|ND|RD|TH)\s+FLOOR\b", re.I), lambda m: f"{m.group(1)}{m.group(2).lower()} Floor"),
    (re.compile(r"\b(BASEMENT|GROUND FLOOR|MEZZANINE|PENTHOUSE|ROOF)\b", re.I), lambda m: m.group(1).title()),
]


def storey_from_title(title: str) -> str:
    """The storey a view's title names ("LEVEL 1 DEMOLITION PLAN" -> "Level 1"), or "" when it names none."""
    for rx, name in _STOREY:
        m = rx.search(title or "")
        if m:
            return name(m)
    return ""


TIDY_MM = 1.0  # a ring simplified by this much: the kernel refused 3 of HPHA-06812's 233 shapes, none after (no area lost)
OPEN_MM = 0.5  # and opened by this much: parts touching at a point come apart (HPHA-06917, a piece with 37 holes)


def tidy(poly) -> list:
    """A polygon as the geometry kernel takes it: opened by ``OPEN_MM`` (shrunk and grown back, square corners kept),
    simplified by ``TIDY_MM``, made valid, outer ring counter-clockwise (holes clockwise); a list, as opening may
    split it. Over the 94 models of 2026-12-22 (7,461 elements) every shape builds; no area is lost to 0.001 %."""
    from shapely.geometry.polygon import orient
    from shapely.validation import make_valid
    opened = poly.buffer(-OPEN_MM, join_style=2).buffer(OPEN_MM, join_style=2)  # first: simplifying can rejoin them
    q = (opened if not opened.is_empty else poly).simplify(TIDY_MM, preserve_topology=True)
    if not q.is_valid:
        q = make_valid(q)
    return [orient(g, 1.0) for g in getattr(q, "geoms", [q]) if g.geom_type == "Polygon" and g.area > 0]


def _rings(poly, origin: Tuple[float, float]):
    """A polygon's outer and inner rings in metres about ``origin``, without the closing point."""
    ox, oy = origin

    def ring(coords):
        pts = [(x / 1000.0 - ox, y / 1000.0 - oy) for x, y in list(coords)[:-1]]
        return pts
    return ring(poly.exterior.coords), [ring(r.coords) for r in poly.interiors]


def write_ifc(path: str, *, walls_mm: Sequence, wall_height_m: float, rooms: Sequence = (), doors: Sequence = (),
              door_height_m: float = 2.134, origin_m: Tuple[float, float] = (0.0, 0.0), project: str = "",
              storey: str = "", source: Optional[Dict[str, str]] = None,
              elevation_m: Optional[float] = None) -> Dict[str, int]:
    """Write ``path`` and return how many walls, spaces and doors it holds.

    ``walls_mm``: shapely polygons in mm (y up, as ``WallModel.to_mm``). ``rooms``: (polygon in mm, number,
    name, net area m2). ``doors``: dicts with ``leaf`` (polygon in mm), ``width_mm``, ``fire_separation``
    (True / False / None when the sheet has no fire legend) and ``how_found``. ``origin_m``: subtracted from
    every point, in metres (the ``.glb``'s ``origin_m``). ``elevation_m``: the storey's height above the job's
    datum when the sheets print it (``model3d/levels.py``); the storey's Elevation, the model stays at its own
    floor (z = 0 is the floor) unless it is placed in a building (``write_building_ifc``)."""
    counts = write_building_ifc(path, project=project, storeys=[{
        "name": storey, "walls_mm": walls_mm, "wall_height_m": wall_height_m, "rooms": rooms, "doors": doors,
        "door_height_m": door_height_m, "origin_m": origin_m, "source": source, "elevation_m": elevation_m,
        "z_m": 0.0}])
    return {k: counts[k] for k in ("walls", "spaces", "doors")}


def write_building_ifc(path: str, *, project: str = "", storeys: Sequence[dict], building: str = "Building",
                       building_source: Optional[Dict[str, str]] = None) -> Dict[str, int]:
    """One IFC4 building of several storeys (``model3d/stack.py``, learning/46): each a dict of ``write_ifc``'s
    arguments (``name``, ``walls_mm``, ``wall_height_m``, ``rooms``, ``doors``, ``door_height_m``, ``origin_m``,
    ``source``, ``elevation_m``) plus where it stands in the building: ``offset_m`` (x, y in metres, added after
    ``origin_m`` is taken off) and ``z_m`` (its floor's height; default its ``elevation_m``). Returns the
    counts of storeys, walls, spaces and doors."""
    import numpy as np
    import ifcopenshell
    import ifcopenshell.api
    import ifcopenshell.util.shape_builder as sb
    from ifcopenshell.api import run

    f = ifcopenshell.file(schema="IFC4")
    proj = run("root.create_entity", f, ifc_class="IfcProject", name=project or "Drawing")
    # metres, square metres, cubic metres (the API's default length is the millimetre)
    run("unit.assign_unit", f, units=[run("unit.add_si_unit", f, unit_type=t)
                                      for t in ("LENGTHUNIT", "AREAUNIT", "VOLUMEUNIT", "PLANEANGLEUNIT")])
    model = run("context.add_context", f, context_type="Model")
    body = run("context.add_context", f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW",
               parent=model)
    site = run("root.create_entity", f, ifc_class="IfcSite", name="Site")
    bldg = run("root.create_entity", f, ifc_class="IfcBuilding", name=building or "Building")
    run("aggregate.assign_object", f, products=[site], relating_object=proj)
    run("aggregate.assign_object", f, products=[bldg], relating_object=site)
    for el in (site, bldg):
        run("geometry.edit_object_placement", f, product=el, matrix=np.eye(4))
    if building_source:
        pset = run("pset.add_pset", f, product=bldg, name="BaseLINE_Source")
        run("pset.edit_pset", f, pset=pset, properties={k.title(): str(v) for k, v in building_source.items()
                                                         if v not in (None, "")})
    builder = sb.ShapeBuilder(f)
    totals = {"storeys": 0, "walls": 0, "spaces": 0, "doors": 0}
    for st in storeys:
        origin_m = st.get("origin_m") or (0.0, 0.0)
        dx, dy = st.get("offset_m") or (0.0, 0.0)
        elev = st.get("elevation_m")
        z = st.get("z_m") if st.get("z_m") is not None else (elev or 0.0)
        wall_h, door_h = float(st["wall_height_m"]), float(st.get("door_height_m") or 2.134)
        level = run("root.create_entity", f, ifc_class="IfcBuildingStorey", name=st.get("name") or "Storey")
        run("aggregate.assign_object", f, products=[level], relating_object=bldg)
        at = np.eye(4)
        at[:3, 3] = (dx, dy, z)
        run("geometry.edit_object_placement", f, product=level, matrix=at.copy())
        if elev is not None:
            level.Elevation = float(elev)

        def body_of(poly, height: float):
            solids = []
            for part in tidy(poly):
                outer, inner = _rings(part, origin_m)
                profile = builder.profile(builder.polyline(outer, closed=True),
                                          inner_curves=[builder.polyline(r, closed=True) for r in inner if len(r) >= 3])
                solids.append(builder.extrude(profile, magnitude=height, position=(0.0, 0.0, 0.0)))
            return builder.get_representation(body, solids)

        def place(el, poly, height):
            run("geometry.edit_object_placement", f, product=el, matrix=at.copy())
            run("geometry.assign_representation", f, product=el, representation=body_of(poly, height))

        walls = []
        for i, poly in enumerate(p for p in st.get("walls_mm") or () if p.area > 0):
            w = run("root.create_entity", f, ifc_class="IfcWall", name=f"Wall piece {i + 1}",
                    predefined_type="NOTDEFINED")
            place(w, poly, wall_h)
            walls.append(w)
        spaces = []
        for poly, number, name, area in st.get("rooms") or ():
            sp = run("root.create_entity", f, ifc_class="IfcSpace", name=number or "", predefined_type="INTERNAL")
            sp.LongName = name or None
            place(sp, poly, wall_h)
            q = run("pset.add_qto", f, product=sp, name="Qto_SpaceBaseQuantities")
            run("pset.edit_qto", f, qto=q, properties={"NetFloorArea": float(round(area, 3)),
                                                        "NetPerimeter": float(round(poly.exterior.length / 1000.0, 3)),
                                                        "Height": float(wall_h)})
            spaces.append(sp)
        door_els = []
        for i, d in enumerate(st.get("doors") or ()):
            el = run("root.create_entity", f, ifc_class="IfcDoor", name=f"D{i + 1}")
            el.OverallWidth = float(d["width_mm"]) / 1000.0
            el.OverallHeight = door_h
            place(el, d["leaf"], door_h)
            props = {"HowFound": d.get("how_found") or ""}
            if d.get("fire_separation") is not None:
                props["InFireSeparation"] = bool(d["fire_separation"])
            pset = run("pset.add_pset", f, product=el, name="BaseLINE_Door")
            run("pset.edit_pset", f, pset=pset, properties=props)
            door_els.append(el)
        contained = walls + door_els
        if contained:
            run("spatial.assign_container", f, products=contained, relating_structure=level)
        if spaces:
            run("aggregate.assign_object", f, products=spaces, relating_object=level)
        src = {k.title(): str(v) for k, v in (st.get("source") or {}).items() if v not in (None, "")}
        src["Measurements"] = ("every size measured on the drawing at its scale (not surveyed); walls are the "
                               "drawing's wall footprint in merged pieces")
        pset = run("pset.add_pset", f, product=level, name="BaseLINE_Source")
        run("pset.edit_pset", f, pset=pset, properties=src)
        totals["storeys"] += 1
        totals["walls"] += len(walls)
        totals["spaces"] += len(spaces)
        totals["doors"] += len(door_els)
    f.write(path)
    return totals
