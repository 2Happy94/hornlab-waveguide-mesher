"""Bounded passive annular vanes with explicit passage and shell topology."""

import math
from dataclasses import asdict, dataclass
from urllib.parse import quote

from .errors import control_refusal

FEATURE = "native-phase-plug-passages-v1"


@dataclass(frozen=True)
class PhasePlug:
    """A closed linearly tapered central body or annular vane, in horn mm."""

    id: str
    z0_mm: float
    z1_mm: float
    inner0_mm: float
    outer0_mm: float
    inner1_mm: float
    outer1_mm: float

    def __post_init__(self):
        if (
            not isinstance(self.id, str)
            or not self.id.strip()
            or self.id != self.id.strip()
            or len(self.id) > 128
        ):
            raise control_refusal('passive body ID must be a nonempty trimmed string', 'Phase plug and annular vanes', 'Enter a distinct nonempty identifier for each passive body in Identifiers.', message='Passive body ID must be a nonempty trimmed string.')
        for name in self.__dataclass_fields__:
            if name == "id":
                continue
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise control_refusal("passive dimensions must be finite numbers", 'Phase plug and annular vanes', 'Enter finite phase plug positions and radii.', message='A phase plug dimension is not finite.')
            object.__setattr__(self, name, float(value) if value else 0.0)
        if self.z1_mm - self.z0_mm <= 0.1:
            raise control_refusal("passive body length must exceed 0.1 mm", 'Phase plug and annular vanes', 'Move its end planes more than 0.1 mm apart.', message='The phase plug is too short.')
        if min(self.inner0_mm, self.inner1_mm) < 0:
            raise control_refusal("passive inner radii cannot be negative", 'Phase plug and annular vanes', 'Enter nonnegative Inner radii.', message='A phase plug inner radius is negative.')
        if (self.inner0_mm == 0) != (self.inner1_mm == 0):
            raise control_refusal("central and annular topology cannot change along a body", 'Phase plug and annular vanes', 'Use zero at both Inner radii for a solid body, or positive values at both ends for an annular body.', message='The phase plug changes between solid and annular along its length.')
        if min(self.outer0_mm - self.inner0_mm, self.outer1_mm - self.inner1_mm) <= 0.1:
            raise control_refusal("passive thickness must exceed 0.1 mm", 'Phase plug and annular vanes', 'Increase Outer radius or reduce Inner radius to leave more than 0.1 mm thickness at both ends.', message='The phase plug wall is too thin.')
        if self.inner0_mm and min(self.inner0_mm, self.inner1_mm) <= 0.1:
            raise control_refusal("annular inner passage radius must exceed 0.1 mm", 'Phase plug and annular vanes', 'Increase both Inner radii above 0.1 mm.', message='The phase plug inner passage is too narrow.')

    def to_dict(self):
        return asdict(self)

    @property
    def thickness_mm(self):
        return min(self.outer0_mm - self.inner0_mm, self.outer1_mm - self.inner1_mm)

    @property
    def volume_mm3(self):
        return (
            math.pi
            * (self.z1_mm - self.z0_mm)
            / 3
            * (
                self.outer0_mm**2
                + self.outer0_mm * self.outer1_mm
                + self.outer1_mm**2
                - self.inner0_mm**2
                - self.inner0_mm * self.inner1_mm
                - self.inner1_mm**2
            )
        )

    @property
    def edges(self):
        vertices = [
            (self.inner0_mm, self.z0_mm),
            (self.outer0_mm, self.z0_mm),
            (self.outer1_mm, self.z1_mm),
            (self.inner1_mm, self.z1_mm),
        ]
        return {
            "plug/" + quote(self.id, safe="") + "/" + name: (a, b)
            for name, a, b in zip(
                ("inlet", "outer", "outlet", "inner"),
                vertices,
                vertices[1:] + vertices[:1],
            )
            if a[0] or b[0]
        }

    def radius(self, z, *, inner=False):
        a, b = (
            (self.inner0_mm, self.inner1_mm)
            if inner
            else (self.outer0_mm, self.outer1_mm)
        )
        return a + (b - a) * (z - self.z0_mm) / (self.z1_mm - self.z0_mm)


@dataclass(frozen=True)
class ContourPlug:
    """A closed passive solid of revolution with a free meridian, in horn mm.

    ``meridian_mm`` runs from one axis point (r = 0) through points with
    r > 0 back to another axis point; the axis closes the polygon. Unlike
    ``PhasePlug`` it may sit anywhere in the air between the source and the
    mouth, for example a bullet in the throat whose underside follows a cone
    and dust cap at a constant gap. Clearances are checked against the actual
    source contour and horn wall, not against the throat plane.
    """

    id: str
    meridian_mm: tuple

    def __post_init__(self):
        if (
            not isinstance(self.id, str)
            or not self.id.strip()
            or self.id != self.id.strip()
            or len(self.id) > 128
        ):
            raise control_refusal('passive body ID must be a nonempty trimmed string', 'Phase plug and annular vanes', 'Enter a distinct nonempty identifier for each passive body in Identifiers.', message='Passive body ID must be a nonempty trimmed string.')
        try:
            points = tuple((float(r), float(z)) for r, z in self.meridian_mm)
            raw = [v for point in self.meridian_mm for v in point]
        except (TypeError, ValueError):
            raise control_refusal("contour plug points must be (r, z) pairs", 'Phase plug and annular vanes', 'Give the plug outline as pairs of radius and height.', message='The plug outline is not a list of (r, z) points.') from None
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in raw):
            raise control_refusal("contour plug points must be finite numbers", 'Phase plug and annular vanes', 'Enter finite numbers for the plug outline.', message='A plug outline point is not finite.')
        if not 3 <= len(points) <= 512:
            raise control_refusal("contour plug needs 3 to 512 points", 'Phase plug and annular vanes', 'Describe the plug outline with 3 to 512 points.', message='The plug outline needs 3 to 512 points.')
        if points[0][0] != 0 or points[-1][0] != 0 or any(r <= 0 for r, _ in points[1:-1]):
            raise control_refusal("contour plug must start and end on the axis with r > 0 between", 'Phase plug and annular vanes', 'Start and end the plug outline on the axis and keep every other point off the axis.', message='The plug outline must start and end on the axis.')
        if points[1][1] != points[0][1] or points[-2][1] != points[-1][1]:
            # A cone apex on the axis meshes into slivers that span a wide
            # azimuth; a small flat disk at each axis end meshes cleanly.
            raise control_refusal("contour plug must meet the axis with flat ends", 'Phase plug and annular vanes', 'Give the plug a small flat face where it meets the axis, top and bottom.', message='The plug outline must meet the axis with a small flat face.')
        ring = list(points)
        segments = list(zip(ring, ring[1:] + ring[:1]))
        if any(math.dist(a, b) <= 0.05 for a, b in segments):
            raise control_refusal("contour plug edges must exceed 0.05 mm", 'Phase plug and annular vanes', 'Remove plug outline points closer than 0.05 mm to the next one.', message='Two plug outline points are too close together.')
        n = len(segments)
        for i in range(n):
            for j in range(i + 1, n):
                if j == i + 1 or (i == 0 and j == n - 1):
                    continue
                if _segments_intersect(*segments[i], *segments[j]):
                    raise control_refusal("contour plug outline must not cross itself", 'Phase plug and annular vanes', 'Change the plug outline so that it does not cross itself.', message='The plug outline crosses itself.')
        if abs(_polygon_moments(points)[0]) <= 0.01:
            raise control_refusal("contour plug must enclose more than 0.01 mm2", 'Phase plug and annular vanes', 'Make the plug thicker.', message='The plug outline encloses no material.')
        object.__setattr__(self, "meridian_mm", points)

    def to_dict(self):
        return {"id": self.id, "meridian_mm": [list(p) for p in self.meridian_mm]}

    @property
    def z0_mm(self):
        return min(z for _, z in self.meridian_mm)

    @property
    def z1_mm(self):
        return max(z for _, z in self.meridian_mm)

    inner0_mm = inner1_mm = 0.0

    @property
    def outer0_mm(self):
        return max(r for r, _ in self.meridian_mm)

    outer1_mm = outer0_mm

    @property
    def thickness_mm(self):
        return self.outer0_mm

    @property
    def volume_mm3(self):
        area, moment = _polygon_moments(self.meridian_mm)
        return abs(2 * math.pi * moment)

    @property
    def edges(self):
        points = self.meridian_mm
        return {
            "plug/" + quote(self.id, safe="") + f"/s{k:03d}": (a, b)
            for k, (a, b) in enumerate(zip(points, points[1:]))
        }

    def radius(self, z):
        best = 0.0
        for a, b in zip(self.meridian_mm, self.meridian_mm[1:]):
            if (a[1] - z) * (b[1] - z) <= 0 and a[1] != b[1]:
                best = max(best, a[0] + (z - a[1]) / (b[1] - a[1]) * (b[0] - a[0]))
        return best


def _polygon_moments(points):
    """Signed area and first moment about the axis (integral of r dA)."""
    area = moment = 0.0
    for (r1, z1), (r2, z2) in zip(points, points[1:] + points[:1]):
        cross = r1 * z2 - r2 * z1
        area += cross / 2
        moment += (r1 + r2) * cross / 6
    return area, moment


def _segments_intersect(a, b, c, d):
    def orient(p, q, r):
        value = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return 0 if abs(value) < 1e-12 else (1 if value > 0 else -1)

    def on(p, q, r):
        return min(p[0], r[0]) - 1e-12 <= q[0] <= max(p[0], r[0]) + 1e-12 and min(p[1], r[1]) - 1e-12 <= q[1] <= max(p[1], r[1]) + 1e-12

    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    if o1 != o2 and o3 != o4:
        return True
    return (o1 == 0 and on(a, c, b)) or (o2 == 0 and on(a, d, b)) or (o3 == 0 and on(c, a, d)) or (o4 == 0 and on(c, b, d))


def make_plug(value):
    """Rebuild a passive body from its canonical dict."""
    if "meridian_mm" in value:
        return ContourPlug(value["id"], tuple(tuple(p) for p in value["meridian_mm"]))
    return PhasePlug(**value)


def _segment_set_distance(edges, segments):
    """Exact minimum distance between two sets of 2D segments (0 if they cross)."""
    import numpy as np

    a, b = np.asarray([s[0] for s in segments], float), np.asarray([s[1] for s in segments], float)
    direction = b - a
    length2 = np.maximum(np.sum(direction**2, axis=-1), 1e-30)
    best = math.inf
    cross = lambda x, y: x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]
    for c, d in edges:
        c, d = np.asarray(c, float), np.asarray(d, float)
        edge = d - c
        for point in (c, d):
            u = np.clip(np.sum((point - a) * direction, axis=-1) / length2, 0, 1)
            best = min(best, float(np.linalg.norm(point - a - u[:, None] * direction, axis=1).min()))
        for points in (a, b):
            u = np.clip((points - c) @ edge / (edge @ edge), 0, 1)
            best = min(best, float(np.linalg.norm(points - c - u[:, None] * edge, axis=1).min()))
        denominator = cross(direction, edge)
        safe = abs(denominator) > 1e-20
        u = np.divide(cross(c - a, edge), denominator, out=np.full(len(a), -1.0), where=safe)
        v = np.divide(cross(c - a, direction), denominator, out=np.full(len(a), -1.0), where=safe)
        if np.any(safe & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)):
            return 0.0
    return best


def source_chords(contour, arc_steps=256):
    """Chords of a source contour in its own frame, with their sag bound."""
    segments, sag = [], 0.0
    for i, s in enumerate(contour.segments):
        a, b = contour.points[i : i + 2]
        if s.kind == "line":
            segments.append(((a.r_mm, a.z_mm), (b.r_mm, b.z_mm)))
            continue
        radius, start, sweep = contour.arc(i)
        cr, cz = s.center_mm
        angles = [start + sweep * k / arc_steps for k in range(arc_steps + 1)]
        ring = [(cr + radius * math.cos(t), cz + radius * math.sin(t)) for t in angles]
        segments.extend(zip(ring, ring[1:]))
        sag = max(sag, radius * (1 - math.cos(abs(sweep) / arc_steps / 2)))
    return segments, sag


def _contour_clearances(assembly, plug):
    if assembly.horn_wall is None:
        raise control_refusal("contour plugs need an attached horn wall", 'Phase plug and annular vanes', 'Attach the horn profile to the assembly to use a plug with a free outline.', message='A plug with a free outline needs the attached horn profile.')
    source = assembly.horn
    axis_low = min(plug.meridian_mm[0][1], plug.meridian_mm[-1][1])
    if axis_low <= source.points[0].z_mm:
        raise control_refusal("contour plug must sit in front of the source", 'Phase plug and annular vanes', 'Move the plug in front of the diaphragm.', message='The plug lies behind the diaphragm.')
    chords, sag = source_chords(source)
    edges = list(plug.edges.values())
    wall = assembly.horn_wall
    wall_chords = [(tuple(c[0]), tuple(c[1])) for c in wall.chords]
    from .general_horn import CHORD_TOLERANCE_MM

    clearances = {
        "source": _segment_set_distance(edges, chords) - sag,
        "mouth": assembly.horn_length_mm - plug.z1_mm,
        "horn-wall": _segment_set_distance(edges, wall_chords) - CHORD_TOLERANCE_MM,
    }
    return clearances


def line_distance(a, b, xyz, origin):
    """Exact point distance to a finite revolved meridian line."""
    import numpy as np

    local = np.asarray(xyz) - np.asarray(origin)
    r, z = np.linalg.norm(local[..., :2], axis=-1), local[..., 2]
    dr, dz = b[0] - a[0], b[1] - a[1]
    t = np.clip(((r - a[0]) * dr + (z - a[1]) * dz) / (dr * dr + dz * dz), 0, 1)
    return np.hypot(r - a[0] - t * dr, z - a[1] - t * dz)


def line_area(a, b):
    return math.pi * (a[0] + b[0]) * math.dist(a, b)


def validate_passages(assembly):
    """Conservative analytical separation of nested, coextensive finite bodies.

    Radial gap divided by maximum meridian slope bounds Euclidean separation.
    This bound includes all end faces; it is not a mesh or sample estimate.
    """
    plugs = assembly.phase_plugs
    if (
        not isinstance(plugs, tuple)
        or len(plugs) > 8
        or any(not isinstance(p, (PhasePlug, ContourPlug)) for p in plugs)
    ):
        raise control_refusal('phase plugs must be a tuple of at most eight canonical bodies', 'Phase plug and annular vanes', 'Keep at most eight bodies in Phase plug and annular vanes.', message='Phase plugs must be a tuple of at most eight canonical bodies.')
    if len({p.id for p in plugs}) != len(plugs):
        raise control_refusal('passive body IDs must be distinct', 'Phase plug and annular vanes', 'Give each passive body a distinct identifier in Identifiers.', message='Passive body IDs must be distinct.')
    if not plugs:
        return {}
    if any(isinstance(p, ContourPlug) for p in plugs):
        if len(plugs) != 1:
            raise control_refusal('a plug with a free outline cannot be combined with other passive bodies', 'Phase plug and annular vanes', 'Use one plug with a free outline, or straight bodies only.', message='A plug with a free outline must be the only passive body.')
        clearances = _contour_clearances(assembly, plugs[0])
        if min(clearances.values()) <= 0.1:
            raise control_refusal("every phase-plug passage must clear by more than 0.1 mm", 'Phase plug and annular vanes', 'Leave more than 0.1 mm between the plug and the diaphragm, horn wall and mouth.', message='The plug is too close to the diaphragm, the horn wall or the mouth.')
        return clearances
    z0, z1 = plugs[0].z0_mm, plugs[0].z1_mm
    if any((p.z0_mm, p.z1_mm) != (z0, z1) for p in plugs):
        raise control_refusal('passage vanes must share inlet and outlet planes', 'Phase plug and annular vanes', 'Use the same Plug inlet Z and Plug outlet Z for every body.', message='Passage vanes must share inlet and outlet planes.')
    source = max(0, assembly.horn.axial_bounds_mm[1])
    clearances = {"source": z0 - source, "mouth": assembly.horn_length_mm - z1}
    if min(clearances.values()) <= 0.1:
        raise control_refusal('passive bodies must clear source and mouth by more than 0.1 mm', 'Phase plug and annular vanes', 'Increase Plug inlet Z or reduce Plug outlet Z to leave more than 0.1 mm at the source and mouth.', message='Passive bodies must clear source and mouth by more than 0.1 mm.')
    throat = assembly.horn.points[-1].r_mm
    slope = (assembly.mouth_radius_mm - throat) / assembly.horn_length_mm
    previous = None
    for p in plugs:
        if previous is not None:
            slopes = [
                (previous.outer1_mm - previous.outer0_mm) / (z1 - z0),
                (p.inner1_mm - p.inner0_mm) / (z1 - z0),
            ]
            gap = min(
                p.inner0_mm - previous.outer0_mm, p.inner1_mm - previous.outer1_mm
            )
            clearances["between/" + p.id] = gap / math.sqrt(
                1 + max(abs(s) for s in slopes) ** 2
            )
        elif p.inner0_mm:
            clearances["central-passage"] = min(p.inner0_mm, p.inner1_mm)
        previous = p
    outer = plugs[-1]
    gap = min(
        throat + slope * z0 - outer.outer0_mm, throat + slope * z1 - outer.outer1_mm
    )
    # Both slopes count: a tapered outer body can reach an adjacent horn point.
    outer_slope = (outer.outer1_mm - outer.outer0_mm) / (z1 - z0)
    clearances["horn-wall"] = (assembly.horn_wall.minimum_body_clearance(outer)
        if assembly.horn_wall is not None else gap / math.sqrt(
            1 + max(abs(slope), abs(outer_slope)) ** 2))
    if min(clearances.values()) <= 0.1:
        raise control_refusal("every phase-plug passage must clear by more than 0.1 mm", 'Phase plug and annular vanes', 'Change the phase plug radii or positions to leave more than 0.1 mm in each passage.', message='Two phase plug surfaces are too close together.')
    return clearances


def wall_edges(assembly):
    if assembly.horn_wall is not None:
        return {}
    r = assembly.horn.points[-1].r_mm
    slope = (assembly.mouth_radius_mm - r) / assembly.horn_length_mm
    if not assembly.phase_plugs:
        return {
            "horn-wall": ((r, 0), (assembly.mouth_radius_mm, assembly.horn_length_mm))
        }
    z0, z1 = assembly.phase_plugs[0].z0_mm, assembly.phase_plugs[0].z1_mm
    zs = [0, z0, z1, assembly.horn_length_mm]
    return {
        "horn-wall/" + role: ((r + slope * a, a), (r + slope * b, b))
        for role, a, b in zip(("inlet", "passage", "outlet"), zs, zs[1:])
    }


def rigid_edges(assembly):
    return {
        **wall_edges(assembly),
        **{key: edge for p in assembly.phase_plugs for key, edge in p.edges.items()},
    }


def surface_targets(assembly, mesh_size_mm, refinement=1):
    """Local refinement of facing walls; leave remote enclosure faces coarse."""
    gap = min(validate_passages(assembly).values()) if assembly.phase_plugs else None
    tolerance = min(0.15, gap / 10) if gap is not None else 0.15
    if any(isinstance(p, ContourPlug) for p in assembly.phase_plugs):
        return _contour_targets(assembly, mesh_size_mm, refinement, tolerance)
    targets = {
        role: min(
            mesh_size_mm,
            math.sqrt(8 * (tolerance / 4 if gap else 0.1) * min(a[0], b[0])),
        )
        for role, (a, b) in wall_edges(assembly).items()
    }
    if assembly.horn_wall is not None:
        targets["horn-wall"] = min(mesh_size_mm,
            math.sqrt(8 * (tolerance / 4 if gap else 0.1)
                      * min(p[0] for p in assembly.horn_wall.poles_mm)))
    if not assembly.phase_plugs:
        return targets
    if type(refinement) is not int or refinement not in (1, 2, 4):
        raise control_refusal('passage refinement must be 1, 2 or 4', 'Phase plug and annular vanes', 'Choose Standard, 2× finer or 4× finer in Passage refinement.', message='Passage refinement must be 1, 2 or 4.')
    if "collar" in assembly.rigid_areas():
        targets["collar"] = min(
            mesh_size_mm, math.sqrt(8 * tolerance / 4 * assembly.woofer.points[-1].r_mm)
        )
    wall_role = "horn-wall" if assembly.horn_wall is not None else "horn-wall/passage"
    targets[wall_role] = min(
        targets[wall_role],
        validate_passages(assembly)["horn-wall"] / 3,
        math.sqrt(8 * tolerance / 4 * assembly.horn.points[-1].r_mm),
    )
    for p in assembly.phase_plugs:
        thickness = p.thickness_mm
        for role, (a, b) in p.edges.items():
            positive = [v for v in (a[0], b[0]) if v > 0]
            targets[role] = min(
                mesh_size_mm,
                gap / 3,
                thickness / 2,
                math.sqrt(8 * tolerance / 4 * min(positive)),
            )
    return {
        role: target / refinement
        if role.startswith("plug/") or role == wall_role
        else target
        for role, target in targets.items()
    }


def _contour_targets(assembly, mesh_size_mm, refinement, tolerance):
    """Refine a free-outline plug and its surroundings by local clearance.

    The plug is usually close to the diaphragm only along its underside, and
    far from a horn wall it never faces, so each plug edge takes a third of its
    own clearance; the horn wall keeps the sag-based size of a plain horn
    unless the plug comes within three of its triangles.
    """
    if type(refinement) is not int or refinement not in (1, 2, 4):
        raise control_refusal('passage refinement must be 1, 2 or 4', 'Phase plug and annular vanes', 'Choose Standard, 2× finer or 4× finer in Passage refinement.', message='Passage refinement must be 1, 2 or 4.')
    plug = assembly.phase_plugs[0]
    clearances = _contour_clearances(assembly, plug)
    # The size a plain attached horn takes; consumers that remesh with one size
    # per face (WG) rely on it. The mesher adds a finer radial size near the throat.
    throat = min(p[0] for p in assembly.horn_wall.poles_mm)
    wall = min(mesh_size_mm, math.sqrt(8 * 0.1 * throat), clearances["horn-wall"] / 3)
    targets = {"horn-wall": wall / refinement}
    chords, sag = source_chords(assembly.horn)
    wall_chords = [(tuple(c[0]), tuple(c[1])) for c in assembly.horn_wall.chords]
    for role, (a, b) in plug.edges.items():
        local = min(_segment_set_distance([(a, b)], chords) - sag,
                    _segment_set_distance([(a, b)], wall_chords),
                    assembly.horn_length_mm - max(a[1], b[1]))
        positive = [v for v in (a[0], b[0]) if v > 0]
        # Chord sag on the face's smallest ring stays at 0.075 mm.
        targets[role] = min(mesh_size_mm, local / 3,
                            math.sqrt(0.6 * max(min(positive), 0.5))) / refinement
    return targets


def passage_contract(assembly):
    clearances = validate_passages(assembly)
    if not clearances:
        return None
    plugs = assembly.phase_plugs
    if isinstance(plugs[0], ContourPlug):
        return {
            "version": 1,
            "clearances_mm": clearances,
            "surface_tolerance_mm": min(0.15, min(clearances.values()) / 10),
            "shell_count": 2,
            "open_passage_count": 1,
            "passages": [{"id": "passage/" + quote(plugs[0].id, safe="") + "/horn-wall"}],
            "bodies": [{"id": plugs[0].id, "genus": 0, "rigid_roles": list(plugs[0].edges)}],
        }
    z0, z1 = plugs[0].z0_mm, plugs[0].z1_mm
    throat = assembly.horn.points[-1].r_mm
    slope = (assembly.mouth_radius_mm - throat) / assembly.horn_length_mm
    passages = []
    previous = None
    for plug in plugs:
        if plug.inner0_mm:
            inner = (previous.outer0_mm, previous.outer1_mm) if previous else (0, 0)
            passages.append(
                {
                    "id": "passage/"
                    + (quote(previous.id, safe="") if previous else "axis")
                    + "/"
                    + quote(plug.id, safe=""),
                    "inlet_radii_mm": [inner[0], plug.inner0_mm],
                    "outlet_radii_mm": [inner[1], plug.inner1_mm],
                }
            )
        previous = plug
    wall0, wall1 = ((assembly.horn_wall.radius_at_z(z0), assembly.horn_wall.radius_at_z(z1))
                    if assembly.horn_wall is not None else (throat + slope * z0, throat + slope * z1))
    passages.append(
        {
            "id": "passage/" + quote(plugs[-1].id, safe="") + "/horn-wall",
            "inlet_radii_mm": [plugs[-1].outer0_mm, wall0],
            "outlet_radii_mm": [plugs[-1].outer1_mm, wall1],
        }
    )
    return {
        "version": 1,
        "clearances_mm": clearances,
        "surface_tolerance_mm": min(0.15, min(clearances.values()) / 10),
        "shell_count": 1 + len(assembly.phase_plugs),
        "open_passage_count": len(passages),
        "passages": passages,
        "bodies": [
            {"id": p.id, "genus": 1 if p.inner0_mm else 0, "rigid_roles": list(p.edges)}
            for p in assembly.phase_plugs
        ],
    }
