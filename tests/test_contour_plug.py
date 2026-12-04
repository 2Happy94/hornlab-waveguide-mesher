"""Free contour plug: a passive body following the source at a fixed gap."""

import json
import math
from dataclasses import replace

import meshio
import numpy as np
import pytest
from hornlab_mesher.assembly_artifact import export_assembly
from hornlab_mesher.errors import UserRefusal as ControlRefusal
from hornlab_mesher.phase_plug import ContourPlug, passage_contract, validate_passages
from hornlab_mesher.source_assembly import SourceAssembly
from hornlab_mesher.source_contour import ContourDrive, cone

GAP = 1.0


def source():
    horn = cone(
        10, 4, cap_radius_mm=3, cap_height_mm=1.5,
        surround_width_mm=2, surround_depth_mm=0.6, land_width_mm=1,
    )
    return replace(horn, physical_source_id="horn", rim_id="horn.rim")


def offset_underside(contour, radius, gap, steps=24):
    """Upper envelope of circles of radius ``gap`` on the source meridian."""
    samples = np.asarray([
        contour.evaluate(i, k / 64) for i in range(len(contour.segments)) for k in range(65)
    ])
    rs = np.linspace(0, radius, steps + 1)
    zs = []
    for r in rs:
        near = np.abs(samples[:, 0] - r) < gap
        zs.append(float(np.max(samples[near, 1] + np.sqrt(gap**2 - (samples[near, 0] - r) ** 2))))
    return list(zip(rs.tolist(), zs))


def plug(contour, radius=4.0, height=9.0, gap=GAP):
    under = offset_underside(contour, radius, gap)
    base = under[-1][1]
    # Ogive from the base corner up to a nose on the axis.
    rho = (radius**2 + height**2) / (2 * radius)
    centre = radius - rho
    top = []
    for k in range(17):
        angle = math.atan2(height, -centre) * (1 - k / 16)
        top.append((centre + rho * math.cos(angle), base + rho * math.sin(angle)))
    top[0] = (0.0, base + height)
    top[-1] = (radius, base)
    return ContourPlug("bullet", tuple(top + under[::-1][1:]))


def model(body=None):
    horn = source()
    assembly = SourceAssembly(horn, None, 70, 70, 40, 7, (0, 0), 24, 18, (0, 0), 0)
    return replace(assembly, phase_plugs=(body or plug(horn),))


def drives(assembly):
    return [ContourDrive("hf", tuple((s.id, 1) for s in assembly.horn.segments if s.role == "moving"))]


def test_contour_plug_identity_clearance_and_preview():
    m = model()
    restored = SourceAssembly.from_dict(json.loads(json.dumps(m.to_dict())))
    assert restored == m
    clearances = validate_passages(m)
    # The underside is an offset of the source: the source clearance is the gap,
    # within the sampling of the test's offset curve.
    assert clearances["source"] == pytest.approx(GAP, abs=0.05)
    assert clearances["horn-wall"] > 0.1
    contract = passage_contract(m)
    assert contract["bodies"][0]["genus"] == 0
    preview = m.preview(radial_steps=8, azimuth_steps=16)
    for key in m.phase_plugs[0].edges:
        assert m.rigid_distance(key, preview[key]).max() < 1e-12


@pytest.mark.parametrize("change", ["touching", "behind", "crossing", "off-axis", "outside"])
def test_contour_plug_refusals(change):
    horn = source()
    body = plug(horn)
    points = list(body.points_mm)
    with pytest.raises(ControlRefusal):
        if change == "touching":
            model(ContourPlug("bullet", tuple((r, z - GAP + 0.05) for r, z in points)))
        elif change == "behind":
            model(ContourPlug("bullet", tuple((r, z - 30) for r, z in points)))
        elif change == "crossing":
            points[3], points[8] = points[8], points[3]
            ContourPlug("bullet", tuple(points))
        elif change == "off-axis":
            ContourPlug("bullet", tuple([(0.5, points[0][1])] + points[1:]))
        else:
            model(ContourPlug("bullet", tuple((r * 4, z) for r, z in points)))


def test_contour_plug_is_the_only_passive_body():
    from hornlab_mesher.phase_plug import PhasePlug

    m = model()
    with pytest.raises(ControlRefusal):
        replace(m, phase_plugs=(m.phase_plugs[0], PhasePlug("vane", 10, 14, 6, 6.5, 7, 7.5)))


def test_contour_plug_mesh_is_certified(tmp_path):
    m = model()
    manifest = export_assembly(m, drives(m), tmp_path / "plug", mesh_size_mm=2)
    quality = manifest["passage_quality"]
    assert len(quality["components"]) == 2
    assert quality["maximum_facet_bound_mm"] <= quality["surface_tolerance_mm"]
    body = next(c for c in quality["components"] if c["id"] == "bullet")
    assert body["euler"] == 2
    assert body["volume_mm3"] == pytest.approx(m.phase_plugs[0].volume_mm3, rel=0.02)
    mesh = meshio.read(tmp_path / "plug" / "preview.msh")
    assert len(mesh.get_cells_type("triangle")) <= 250000
