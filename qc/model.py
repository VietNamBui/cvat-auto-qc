"""Common data structures used by the rule engine.

These classes are independent of CVAT: adapters convert source data into them,
and checks only ever see these types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Severity = Literal["error", "warning"]

# Shape types as used by CVAT; "tag" is a frame-level annotation without geometry.
SHAPE_TYPES = (
    "rectangle",
    "polygon",
    "polyline",
    "points",
    "ellipse",
    "cuboid",
    "mask",
    "skeleton",
    "tag",
)


@dataclass
class Point:
    """One element (keypoint) of a skeleton."""

    name: str
    x: float
    y: float
    occluded: bool = False
    outside: bool = False


@dataclass
class Shape:
    """One annotation object on one frame.

    Tracks are expanded by the adapter into one Shape per frame; all Shapes of a
    track share the same ``uid`` and carry ``track_id``.
    """

    uid: str
    frame: int
    label: str
    type: str
    coords: list[float] = field(default_factory=list)
    attributes: dict[str, str] = field(default_factory=dict)
    occluded: bool = False
    outside: bool = False
    rotation: float = 0.0
    points: list[Point] = field(default_factory=list)  # skeleton elements only
    track_id: int | None = None
    group: int | None = None  # CVAT group id (links e.g. a mask with its box); None/0 = no group
    keyframe: bool = True  # False when produced by interpolation
    cvat_id: int | None = None

    def point(self, name: str) -> Point | None:
        for p in self.points:
            if p.name == name:
                return p
        return None

    def xy_pairs(self) -> list[tuple[float, float]]:
        """All coordinate pairs that describe the geometry (no masks, no tags)."""
        if self.type == "skeleton":
            return [(p.x, p.y) for p in self.points if not p.outside]
        if self.type in ("mask", "tag"):
            return []
        c = self.coords
        return [(c[i], c[i + 1]) for i in range(0, len(c) - 1, 2)]

    def bbox(self) -> tuple[float, float, float, float] | None:
        """Axis-aligned bounding box (x1, y1, x2, y2), or None if no geometry."""
        if self.type == "mask" and len(self.coords) >= 4:
            # CVAT mask points: RLE values followed by [left, top, right, bottom]
            x1, y1, x2, y2 = self.coords[-4:]
            return (x1, y1, x2, y2)
        if self.type == "ellipse" and len(self.coords) >= 4:
            # CVAT ellipse points: [cx, cy, x_right, y_top]
            cx, cy, xr, yt = self.coords[:4]
            rx, ry = abs(xr - cx), abs(cy - yt)
            return (cx - rx, cy - ry, cx + rx, cy + ry)
        pairs = self.xy_pairs()
        if not pairs:
            return None
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        return (min(xs), min(ys), max(xs), max(ys))


@dataclass
class AttributeSpec:
    name: str
    input_type: str  # select | radio | checkbox | number | text
    values: list[str] = field(default_factory=list)
    default: str = ""
    mutable: bool = False


@dataclass
class LabelSpec:
    name: str
    type: str = "any"  # "any" or one of SHAPE_TYPES
    attributes: dict[str, AttributeSpec] = field(default_factory=dict)
    sublabels: list[str] = field(default_factory=list)  # skeleton point names, in order


@dataclass
class FrameInfo:
    index: int
    name: str
    width: int
    height: int


@dataclass
class JobData:
    job_id: int | None
    frames: dict[int, FrameInfo]
    shapes: list[Shape]
    labels: dict[str, LabelSpec]
    task_id: int | None = None
    task_name: str | None = None
    project_id: int | None = None
    project_name: str | None = None
    assignee: str | None = None
    stage: str | None = None
    state: str | None = None
    # Features computed once per job and shared by several rules (e.g. qc/dms_face.py: faces per frame).
    features: dict = field(default_factory=dict, repr=False, compare=False)

    def shapes_on(self, frame: int) -> list[Shape]:
        return [s for s in self.shapes if s.frame == frame]


FINDING_STATUSES = ("violation", "not_evaluable", "pass")


@dataclass
class Finding:
    """What a rule saw on one object / frame. The engine turns a "violation" into a Violation (adds
    rule id, severity, title...).

    Rules that support the 4 QC outcomes also report "pass" (checked, nothing wrong) and
    "not_evaluable" (not enough data or evidence: never counted as PASS). `measures` holds the
    numbers behind the decision, for the reviewer. `title` / `hint`: optional, for a rule whose
    cases need different words than its entry in rules.yaml (e.g. "eyes swapped" vs "eyebrows swapped").
    """

    message: str
    frame: int | None
    shape: Shape | None = None
    point_names: list[str] = field(default_factory=list)
    position: tuple[float, float, float, float] | None = None
    status: str = "violation"
    measures: dict = field(default_factory=dict)
    title: str | None = None
    hint: str | None = None


@dataclass
class Violation:
    """One QC finding, traceable to a rule (``rule_id``) and a guideline sentence (``source``)."""

    rule_id: str
    severity: Severity
    message: str
    frame: int | None
    shape_uid: str | None = None
    label: str | None = None
    point_names: list[str] = field(default_factory=list)
    position: tuple[float, float, float, float] | None = None  # where to place the Issue
    source: str | None = None
    template: str | None = None
    job_id: int | None = None
    title: str | None = None  # plain-language name of the problem (for annotators)
    hint: str | None = None  # how to fix it
    measures: dict = field(default_factory=dict)  # numbers / evidence behind the decision

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "frame": self.frame,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "message": self.message,
            "shape_uid": self.shape_uid,
            "label": self.label,
            "point_names": list(self.point_names),
            "position": list(self.position) if self.position else None,
            "source": self.source,
            "template": self.template,
            "title": self.title,
            "hint": self.hint,
            "measures": dict(self.measures),
        }
