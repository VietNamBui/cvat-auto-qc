"""Rule classes used only by the tests (the frozen rule file tests/fixtures/rules/rules.yaml).

They are the rules that are no longer live (phone, EAR, the 9-point demo face...), written like
real rules: Rule + the algorithms of the library they use, or Rule alone for pure data checks.
Imported by tests/conftest.py. Several classes in one file is fine here: the one-class-per-file
rule applies to qc/.
"""

import math

from qc.algorithms import GeometryTopologyMixin, ShapeRatioMixin
from qc.model import Finding
from qc.rules import Rule


def _value_error(spec, value):
    t = spec.input_type
    if t in ("select", "radio") and value not in spec.values:
        return f"giá trị '{value}' không thuộc {spec.values}"
    if t == "checkbox" and str(value).lower() not in ("true", "false"):
        return f"giá trị '{value}' không phải true/false"
    if t == "number":
        try:
            v = float(value)
        except (TypeError, ValueError):
            return f"giá trị '{value}' không phải số"
        if not math.isfinite(v):
            return f"giá trị '{value}' không phải số hữu hạn"
        if len(spec.values) >= 2 and not float(spec.values[0]) <= v <= float(spec.values[1]):
            return f"giá trị {value} nằm ngoài khoảng [{spec.values[0]}, {spec.values[1]}]"
    return None


class DemoInvalidAttr(Rule):
    """Giá trị attribute không hợp lệ (ngoài danh sách, sai kiểu, ngoài khoảng)."""
    id = "INVALID_ATTR"

    def check(self, job, ctx):
        for s in ctx.shapes():
            spec = job.labels.get(s.label)
            if spec is None:
                continue
            for name, aspec in spec.attributes.items():
                err = _value_error(aspec, s.attributes[name]) if name in s.attributes else None
                if err:
                    yield Finding(f"Attribute '{name}': {err}", s.frame, s)
            for name in s.attributes:
                if name not in spec.attributes:
                    yield Finding(f"Attribute '{name}' không có trong schema của label '{s.label}'", s.frame, s)


class DemoFaceRequiredPointMissing(Rule):
    """Điểm bắt buộc 11, 14 của face không được outside."""
    id = "FACE_REQUIRED_POINT_MISSING"
    labels = ("face",)
    REQUIRED = ("11", "14")

    def check(self, job, ctx):
        self.require_points(ctx, "face", self.REQUIRED)
        for s in self.skeletons(ctx, "face"):
            missing = [n for n in self.REQUIRED if self.visible_point(s, n) is None]
            if missing:
                yield Finding(f"Thiếu điểm bắt buộc (đang outside): {', '.join(missing)}", s.frame, s, missing)


class DemoLRSwap(Rule, GeometryTopologyMixin):
    """Cặp điểm (11,14), (17,19) của face phải đúng thứ tự trái → phải."""
    id = "LR_SWAP"
    labels = ("face",)
    PAIRS = [("11", "14"), ("17", "19")]

    def check(self, job, ctx):
        self.require_points(ctx, "face", [n for p in self.PAIRS for n in p])
        for s in self.skeletons(ctx, "face"):
            bad = self.axis_order_errors(self.points_xy(s), self.PAIRS)
            if bad:
                yield Finding("Có thể bị đảo vị trí: " + "; ".join(f"{a} phải ở bên trái {b}" for a, b, *_ in bad),
                              s.frame, s, [n for a, b, *_ in bad for n in (a, b)])


class DemoAbnormalGeometry(Rule, ShapeRatioMixin):
    """Tỉ lệ rộng mắt / khoảng 17-19 phải trong [{MIN}, {MAX}]."""
    id = "ABNORMAL_GEOMETRY"
    labels = ("face",)
    MIN, MAX = 1.0, 2.0
    NAMES = ("11", "14", "17", "19")

    def check(self, job, ctx):
        self.require_points(ctx, "face", self.NAMES)
        for s in self.skeletons(ctx, "face"):
            xy = self.points_xy(s, self.NAMES, skip_occluded=True)
            if len(xy) < len(self.NAMES):
                continue
            r = self.distance_ratio((xy["11"], xy["14"]), (xy["17"], xy["19"]))
            if r is None:
                yield Finding("Điểm 17 và 19 trùng nhau", s.frame, s, list(self.NAMES))
            elif not self.MIN <= r <= self.MAX:
                yield Finding(f"rộng mắt / khoảng 17-19 = {r:.2f}: hình học bất thường", s.frame, s, list(self.NAMES))


class DemoUnknownLabel(Rule):
    """Label không có trong schema của project."""
    id = "UNKNOWN_LABEL"

    def check(self, job, ctx):
        for s in ctx.shapes(include_outside=True):
            if s.label not in job.labels:
                yield Finding(f"Label '{s.label}' không có trong schema của project", s.frame, s)


class DemoWrongShapeType(Rule):
    """Sai kiểu shape so với label."""
    id = "WRONG_SHAPE_TYPE"

    def check(self, job, ctx):
        for s in ctx.shapes(include_outside=True):
            spec = job.labels.get(s.label)
            if spec is not None and spec.type != "any" and s.type != spec.type:
                yield Finding(f"Label '{s.label}' phải vẽ bằng '{spec.type}', nhưng đang là '{s.type}'", s.frame, s)


class DemoEyeOcc(Rule):
    """Cụm 9 điểm mắt 11–19 của face cùng trạng thái occluded."""
    id = "EYE_OCC"
    labels = ("face",)
    GROUP = [str(i) for i in range(11, 20)]

    def check(self, job, ctx):
        self.require_points(ctx, "face", self.GROUP)
        for s in self.skeletons(ctx, "face"):
            pts = [p for p in (self.visible_point(s, n) for n in self.GROUP) if p is not None]
            flagged = [p.name for p in pts if p.occluded]
            if 0 < len(flagged) < len(pts):
                yield Finding(f"Cụm điểm có trạng thái occluded lẫn lộn: {len(flagged)}/{len(pts)} điểm occluded "
                              f"({', '.join(flagged)})", s.frame, s, [p.name for p in pts])


class DemoEyeStateEar(Rule, ShapeRatioMixin):
    """EAR khớp eye_state: < {LOW} mà open, > {HIGH} mà closed là sai."""
    id = "EYE_STATE_EAR"
    labels = ("face",)
    LOW, HIGH = 0.20, 0.25
    HORIZONTAL, VERTICAL = ("11", "14"), [("12", "16"), ("13", "15")]

    def check(self, job, ctx):
        names = [*self.HORIZONTAL, *(n for p in self.VERTICAL for n in p)]
        self.require_points(ctx, "face", names)
        self.require_attribute(ctx, "face", "eye_state")
        for s in self.skeletons(ctx, "face"):
            state = s.attributes.get("eye_state")
            xy = self.points_xy(s, names, skip_occluded=True)
            if state is None or len(xy) < len(set(names)):
                continue
            ear = self.opening_ratio((xy["11"], xy["14"]), [(xy[a], xy[b]) for a, b in self.VERTICAL])
            if ear is None:
                continue
            if ear < self.LOW and state == "open":
                yield Finding(f"EAR={ear:.3f} < {self.LOW:g} nhưng eye_state=open", s.frame, s, names)
            elif ear > self.HIGH and state == "closed":
                yield Finding(f"EAR={ear:.3f} > {self.HIGH:g} nhưng eye_state=closed", s.frame, s, names)


def _phone_frames(ctx):
    """frame -> (faces with phone_usage=true, faces with the attribute, visible phone boxes)."""
    for frame in sorted(ctx.by_frame):
        owners = [s for s in ctx.shapes(label="face", frame=frame) if "phone_usage" in s.attributes]
        if owners:
            using = [s for s in owners if str(s.attributes["phone_usage"]).strip().lower() == "true"]
            # presence ignores taint: a broken phone box is still a phone box
            phones = [s for s in ctx.by_frame[frame] if s.label == "phone" and not s.outside]
            yield frame, using, phones


class DemoPhoneBox(Rule):
    """phone_usage=true thì frame phải có box phone."""
    id = "PHONE_BOX"
    labels = ("face",)

    def check(self, job, ctx):
        self.require_attribute(ctx, "face", "phone_usage")
        for frame, using, phones in _phone_frames(ctx):
            if using and not phones:
                for s in using:
                    yield Finding("phone_usage=true nhưng frame không có 'phone'", frame, s)


class DemoPhoneBoxRev(Rule):
    """Có box phone nhưng không object nào có phone_usage=true."""
    id = "PHONE_BOX_REV"
    labels = ("face",)

    def check(self, job, ctx):
        self.require_attribute(ctx, "face", "phone_usage")
        for frame, using, phones in _phone_frames(ctx):
            if phones and not using:
                for p in phones:
                    yield Finding("Có 'phone' nhưng không object nào có phone_usage=true", frame, p)
