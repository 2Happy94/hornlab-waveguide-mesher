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

    @property
    def volume_mm3(self):
        """Exact frustum (or annular frustum) volume."""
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


def _plug_id(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or len(value) > 128
    ):
        raise control_refusal('passive body ID must be a nonempty trimmed string', 'Phase plug and annular vanes', 'Enter a distinct nonempty identifier for each passive body in Identifiers.', message='Passive body ID must be a nonempty trimmed string.')


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_cross(a, b, c, d):
    """True when closed segments ab and cd share a point."""
    d1, d2, d3, d4 = _cross(c, d, a), _cross(c, d, b), _cross(a, b, c), _cross(a, b, d)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and d1 and d2 and d3 and d4:
        return True

    def on(p, q, r):
        return (
            _cross(p, q, r) == 0
            and min(p[0], q[0]) <= r[0] <= max(p[0], q[0])
            and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])
        )

    return on(c, d, a) or on(c, d, b) or on(a, b, c) or on(a, b, d)


@dataclass(frozen=True)
class ContourPlug:
    """A closed solid of revolution with a free polygonal meridian, in horn mm.

    ``points_mm`` runs from one pole on the axis around the body to the other
    pole; the axis closes the meridian. Unlike the linearly tapered
    ``PhasePlug`` it may follow a measured source at a fixed gap and reach
    behind the throat plane, as long as it clears the source, the horn wall
    and the mouth. It is the only passive body of its assembly.
    """

    id: str
    points_mm: tuple

    kind = "contour"
    inner0_mm = 0.0
    inner1_mm = 0.0

    def __post_init__(self):
        _plug_id(self.id)
        try:
            points = tuple(tuple(p) for p in self.points_mm)
        except TypeError:
            points = ()
        if not 4 <= len(points) <= 256 or any(len(p) != 2 for p in points):
            raise control_refusal("contour plug needs 4 to 256 meridian points", 'Phase plug and annular vanes', 'Describe the plug with 4 to 256 (radius, z) points from axis to axis.', message='The contour plug needs 4 to 256 meridian points.')
        for p in points:
            if any(type(x) not in (int, float) or not math.isfinite(x) for x in p):
                raise control_refusal("passive dimensions must be finite numbers", 'Phase plug and annular vanes', 'Enter finite phase plug positions and radii.', message='A phase plug dimension is not finite.')
        points = tuple((float(r) if r else 0.0, float(z) if z else 0.0) for r, z in points)
        if points[0][0] != 0 or points[-1][0] != 0 or any(r <= 0.1 for r, _ in points[1:-1]):
            raise control_refusal("contour plug must start and end on the axis and stay off it in between", 'Phase plug and annular vanes', 'Start and end the plug outline on the axis and keep every other point more than 0.1 mm from it.', message='The contour plug outline must run from the axis around the body back to the axis.')
        if abs(points[0][1] - points[-1][1]) <= 0.1:
            raise control_refusal("passive body length must exceed 0.1 mm", 'Phase plug and annular vanes', 'Move its end planes more than 0.1 mm apart.', message='The phase plug is too short.')
        closed = list(zip(points, points[1:] + points[:1]))
        if any(math.dist(a, b) <= 1e-6 for a, b in closed):
            raise control_refusal("contour plug has a repeated point", 'Phase plug and annular vanes', 'Remove repeated points from the plug outline.', message='The contour plug outline repeats a point.')
        n = len(closed)
        for i in range(n):
            for j in range(i + 1, n):
                if j == i + 1 or (i == 0 and j == n - 1):
                    continue
                if _segments_cross(*closed[i], *closed[j]):
                    raise control_refusal("contour plug outline crosses itself", 'Phase plug and annular vanes', 'Change the plug outline so it does not cross itself.', message='The contour plug outline crosses itself.')
        # Canonical counterclockwise meridian in (r, z), as PhasePlug's
        # inlet/outer/outlet/inner order: outward normals follow from it.
        signed = sum(a[0] * b[1] - b[0] * a[1] for a, b in closed)
        if signed < 0:
            points = points[::-1]
        object.__setattr__(self, "points_mm", points)
        if self.volume_mm3 <= 1e-6:
            raise control_refusal("passive thickness must exceed 0.1 mm", 'Phase plug and annular vanes', 'Give the plug a real thickness.', message='The phase plug wall is too thin.')

    def to_dict(self):
        return {"kind": self.kind, "id": self.id, "points_mm": [list(p) for p in self.points_mm]}

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        if value.pop("kind", None) != cls.kind or set(value) != {"id", "points_mm"}:
            raise ValueError("unsupported contour plug fields")
        return cls(value["id"], tuple(tuple(p) for p in value["points_mm"]))

    @property
    def edges(self):
        prefix = "plug/" + quote(self.id, safe="") + "/e"
        return {
            f"{prefix}{k:03d}": (a, b)
            for k, (a, b) in enumerate(zip(self.points_mm, self.points_mm[1:]))
        }

    @property
    def z0_mm(self):
        return min(z for _, z in self.points_mm)

    @property
    def z1_mm(self):
        return max(z for _, z in self.points_mm)

    @property
    def max_radius_mm(self):
        return max(r for r, _ in self.points_mm)

    def radius(self, z, *, inner=False):
        """Largest meridian radius in the plane z (0 when the plane misses the body)."""
        if inner:
            return 0.0
        best = 0.0
        for (r0, z0), (r1, z1) in zip(self.points_mm, self.points_mm[1:]):
            if min(z0, z1) <= z <= max(z0, z1):
                best = max(best, r0 if z0 == z1 else r0 + (r1 - r0) * (z - z0) / (z1 - z0))
                if z0 == z1:
                    best = max(best, r1)
        return best

    @property
    def volume_mm3(self):
        """Pappus volume of the closed meridian polygon (the axis closes it)."""
        closed = list(zip(self.points_mm, self.points_mm[1:] + self.points_mm[:1]))
        total = sum((r0 * r0 + r0 * r1 + r1 * r1) * (z1 - z0) for (r0, z0), (r1, z1) in closed)
        return abs(math.pi / 3 * total)


def passive_body_from_dict(value):
    """Canonical passive body from its serialized form."""
    if isinstance(value, dict) and value.get("kind") == ContourPlug.kind:
        return ContourPlug.from_dict(value)
    return PhasePlug(**value)


def _min_segment_distance(edges, others):
    """Exact 2D minimum distance between two sets of segments; 0 when any cross.

    ``edges`` (N, 2, 2) and ``others`` (M, 2, 2) as [[r, z], [r, z]].
    """
    import numpy as np

    p, q = np.broadcast_arrays(
        np.asarray(edges, dtype=float)[:, None], np.asarray(others, dtype=float)[None, :]
    )
    a, b, c, d = p[..., 0, :], p[..., 1, :], q[..., 0, :], q[..., 1, :]

    def cross(o, x, y):
        return (x[..., 0] - o[..., 0]) * (y[..., 1] - o[..., 1]) - (x[..., 1] - o[..., 1]) * (y[..., 0] - o[..., 0])

    d1, d2, d3, d4 = cross(c, d, a), cross(c, d, b), cross(a, b, c), cross(a, b, d)
    if np.any((d1 * d2 < 0) & (d3 * d4 < 0)):
        return 0.0

    def point_segment(x, s, t):
        direction = t - s
        length = np.sum(direction * direction, axis=-1)
        u = np.clip(np.divide(np.sum((x - s) * direction, axis=-1), length, out=np.zeros_like(length), where=length > 0), 0, 1)
        return np.linalg.norm(x - s - u[..., None] * direction, axis=-1)

    return float(
        np.minimum.reduce(
            [point_segment(a, c, d), point_segment(b, c, d), point_segment(c, a, b), point_segment(d, a, b)]
        ).min()
    )


def _source_chords(contour, tolerance=1e-4):
    """Chords within ``tolerance`` of every source segment, and that tolerance."""
    chords = []
    for i, segment in enumerate(contour.segments):
        a, b = contour.points[i : i + 2]
        if segment.kind == "line":
            chords.append(((a.r_mm, a.z_mm), (b.r_mm, b.z_mm)))
            continue
        radius, _, sweep = contour.arc(i)
        # Sagitta of n equal chords: radius * (1 - cos(sweep / 2n)).
        n = 1
        while radius * (1 - math.cos(abs(sweep) / (2 * n))) > tolerance and n < 4096:
            n *= 2
        samples = [contour.evaluate(i, k / n) for k in range(n + 1)]
        chords.extend(zip(samples, samples[1:]))
    return chords, tolerance


def _domain_polygon(assembly):
    """Ordered meridian of the air inside source, horn wall and mouth plane."""
    import numpy as np

    contour = assembly.horn
    outline = []
    for i, _ in enumerate(contour.segments):
        outline.extend(contour.evaluate(i, k / 32) for k in range(32))
    outline.append((contour.points[-1].r_mm, contour.points[-1].z_mm))
    if assembly.horn_wall is not None:
        wall = assembly.horn_wall.evaluate(np.linspace(0, 1, 2049))
        outline.extend((float(r), float(z)) for r, z in wall[1:])
    else:
        outline.append((assembly.mouth_radius_mm, assembly.horn_length_mm))
    outline.append((0.0, assembly.horn_length_mm))
    return outline


def _inside(point, polygon):
    """Even-odd ray test along +r."""
    r, z = point
    inside = False
    for (r0, z0), (r1, z1) in zip(polygon, polygon[1:] + polygon[:1]):
        if (z0 > z) != (z1 > z):
            if r < r0 + (z - z0) * (r1 - r0) / (z1 - z0):
                inside = not inside
    return inside


def _contour_clearances(assembly, plug):
    """Clearances of a free contour plug to source, horn wall and mouth."""
    edges = list(plug.edges.values())
    chords, sagitta = _source_chords(assembly.horn)
    clearances = {
        "source": _min_segment_distance(edges, chords) - sagitta,
        "mouth": assembly.horn_length_mm - plug.z1_mm,
    }
    if assembly.horn_wall is not None:
        from .general_horn import CHORD_TOLERANCE_MM

        clearances["horn-wall"] = (
            _min_segment_distance(edges, assembly.horn_wall.chords) - CHORD_TOLERANCE_MM
        )
    else:
        wall = [((assembly.horn.points[-1].r_mm, 0.0), (assembly.mouth_radius_mm, assembly.horn_length_mm))]
        clearances["horn-wall"] = _min_segment_distance(edges, wall)
    if min(clearances.values()) <= 0.1:
        raise control_refusal("every phase-plug passage must clear by more than 0.1 mm", 'Phase plug and annular vanes', 'Leave more than 0.1 mm between the plug and the source, the horn wall and the mouth.', message='The phase plug is too close to the source, the horn wall or the mouth.')
    domain = _domain_polygon(assembly)
    if not all(_inside(p, domain) for p in plug.points_mm[1:-1]):
        raise control_refusal('passive body lies outside the horn', 'Phase plug and annular vanes', 'Place the plug inside the horn, in front of the source.', message='The phase plug lies outside the horn or behind the source.')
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
            raise control_refusal('a contour plug must be the only passive body', 'Phase plug and annular vanes', 'Use the contour plug on its own, without annular vanes.', message='A contour plug must be the only passive body.')
        return _contour_clearances(assembly, plugs[0])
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
    roles = ("inlet", "passage", "outlet")
    if isinstance(assembly.phase_plugs[0], ContourPlug) and z0 <= 0:
        # A contour plug may start behind the throat plane, in the source.
        zs, roles = (([0, z1, assembly.horn_length_mm], ("passage", "outlet"))
                     if z1 > 0 else ([0, assembly.horn_length_mm], ("passage",)))
    return {
        "horn-wall/" + role: ((r + slope * a, a), (r + slope * b, b))
        for role, a, b in zip(roles, zs, zs[1:])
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
        thickness = (p.max_radius_mm if isinstance(p, ContourPlug)
                     else min(p.outer0_mm - p.inner0_mm, p.outer1_mm - p.inner1_mm))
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
            "passages": [{"id": "passage/" + quote(plugs[0].id, safe="") + "/horn-wall",
                          "kind": "contour"}],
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
