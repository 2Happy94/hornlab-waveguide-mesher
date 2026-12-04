"""Free-meridian passive plug floating in front of a cone and dust cap."""

import json
import math
from dataclasses import replace

import meshio
import numpy as np
import pytest
from hornlab_mesher.assembly_artifact import export_assembly
from hornlab_mesher.errors import UserRefusal
from hornlab_mesher.phase_plug import ContourPlug, PhasePlug, passage_contract, validate_passages
from hornlab_mesher.source_assembly import SourceAssembly
from hornlab_mesher.source_contour import (
    ContourDrive, ContourPoint, ContourSegment, SourceContour)

UNDERSIDE = ((0, -3), (1, -3), (3.5, -3.8), (6, -2.2))
FLANK = ((5, 8), (2.5, 16), (0.5, 20), (0, 20))


def horn_config():
    return {"formula": "OSSE", "mode": "bare", "profile": {
        "L_mm": 40, "r0_mm": 12, "a_deg": 35, "a0_deg": 10, "k": 1.25,
        "s": 0.7, "n": 4, "q": 0.995}, "mesh": {
        "angular_segments": 64, "length_segments": 32,
        "throat_res_mm": 2, "mouth_res_mm": 3, "rear_res_mm": 3}}


def cone_with_cap():
    return SourceContour("hf/source", "hf.rim", (
        ContourPoint("pole", 0, -5), ContourPoint("cap.edge", 4, -6),
        ContourPoint("rim", 12, 0)), (
        ContourSegment("cap", "pole", "cap.edge"),
        ContourSegment("cone", "cap.edge", "rim")))


def case(meridian=UNDERSIDE + FLANK, extra=()):
    model = SourceAssembly.attach(cone_with_cap(), horn_config(), width_mm=150,
        height_mm=150, depth_mm=90, front_z_mm=7,
        phase_plugs=(ContourPlug("bullet", meridian), *extra))
    drives = [ContourDrive("hf", (("cap", 1), ("cone", 1)), "axial")]
    return model, drives


def test_roundtrip_clearance_and_contract():
    model, _ = case()
    restored = SourceAssembly.from_dict(json.loads(json.dumps(model.to_dict())))
    assert restored == model and restored.geometry_sha256 == model.geometry_sha256
    clearances = validate_passages(model)
    # Underside corner (6, -2.2) above the cone line (4, -6)-(12, 0).
    corner = np.array([6, -2.2])
    a, b = np.array([4, -6]), np.array([12, 0])
    t = np.clip((corner - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    assert clearances["source"] <= np.linalg.norm(corner - a - t * (b - a)) + 1e-9
    assert clearances["source"] > 1
    assert clearances["mouth"] == pytest.approx(model.horn_length_mm - 20)
    contract = passage_contract(model)
    assert contract["bodies"][0]["genus"] == 0 and contract["shell_count"] == 2
    preview = model.preview(radial_steps=8, azimuth_steps=16)
    for key in model.phase_plugs[0].edges:
        assert model.rigid_distance(key, preview[key]).max() < 1e-12


@pytest.mark.parametrize("meridian", [
    ((0, -3), (3, -3)),                                # too few points
    ((0, -3), (3, -3), (3, 5), (1, 5)),                # does not return to axis
    ((0, 0), (1, 0), (5, 5), (5, 0), (1, 5), (0, 5)),  # crosses itself
    ((0, -3), (1, -3), (0, 5), (3, 6), (0, 6)),        # interior point on axis
    ((0, -3), (1, -3), (float("nan"), 0), (0, 0)),
    ((0, -3), (3, 0), (1, 5), (0, 5)),                 # apex on the axis
])
def test_invalid_outline(meridian):
    with pytest.raises(UserRefusal):
        ContourPlug("bullet", meridian)


@pytest.mark.parametrize("meridian,extra", [
    (((0, -5.5), (1, -5.5), (3, -5), (1, 10), (0, 10)), ()),  # behind the dust cap
    (((0, -3), (1, -3), (8, -4), (1, 10), (0, 10)), ()),      # cuts through the cone
    (((0, 2), (1, 2), (40, 10), (1, 18), (0, 18)), ()),       # cuts through the horn wall
    (((0, 2), (1, 2), (3, 10), (1, 60), (0, 60)), ()),        # leaves through the mouth
    (UNDERSIDE + FLANK, (PhasePlug("vane", 2, 6, 7, 8, 8, 9),)),
])
def test_invalid_placement(meridian, extra):
    with pytest.raises(UserRefusal):
        case(meridian, extra)


def test_actual_mesh_closed_body_and_certified_gap(tmp_path):
    model, drives = case()
    manifest = export_assembly(model, drives, tmp_path / "bundle", mesh_size_mm=3)
    quality = manifest["passage_quality"]
    assert quality["certified_clearance_mm"] > 0
    body = next(c for c in quality["components"] if c["id"] == "bullet")
    assert body["euler"] == 2
    assert body["volume_mm3"] == pytest.approx(body["canonical_volume_mm3"], rel=0.02)
    mesh = meshio.read(tmp_path / "bundle" / "preview.msh")
    xyz = mesh.points[mesh.get_cells_type("triangle")]
    plug = model.phase_plugs[0]
    on_plug = np.minimum.reduce([model.rigid_distance(k, xyz).max(axis=1) for k in plug.edges]) < 1e-6
    assert on_plug.sum() > 50
