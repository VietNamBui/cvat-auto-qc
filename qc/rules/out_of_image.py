from qc.algorithms import PointInPolygonMixin
from qc.geometry import is_finite
from qc.model import Finding
from qc.rules.base import Rule

SIDES = {"left": "trái", "top": "trên", "right": "phải", "bottom": "dưới"}


class OutOfImage(Rule, PointInPolygonMixin):
    """Box, polygon hoặc điểm nằm ngoài khung ảnh quá {TOLERANCE} px, hoặc tọa độ không hợp lệ (NaN/Inf).
    Điểm đã đánh outside thì bỏ qua."""

    id = "OUT_OF_IMAGE"
    TOLERANCE = 1.0  # px được phép lệch ra ngoài mép ảnh

    def check(self, job, ctx):
        for s in ctx.shapes():
            if s.type == "tag":
                continue
            # 1. coordinates must be numbers (data check, no algorithm)
            if s.type == "skeleton":
                bad = [p.name for p in s.points if not is_finite(p.x, p.y)]
                if bad:
                    yield Finding(f"Điểm {', '.join(bad)} có tọa độ không hợp lệ (NaN/Inf)", s.frame, s, bad)
                    continue
            elif not is_finite(*s.coords):
                yield Finding("Tọa độ không hợp lệ (NaN/Inf)", s.frame, s)
                continue
            # 2. inside the image rectangle (point in polygon, the polygon being the image)
            info = job.frames.get(s.frame)
            if info is None or not info.width or not info.height:
                continue
            image = (0, 0, info.width, info.height)
            if s.type == "skeleton":
                out = [n for n, xy in self.points_xy(s).items() if not self.inside_rect(xy, image, self.TOLERANCE)]
                if out:
                    yield Finding(f"Điểm {', '.join(out)} nằm ngoài ảnh {info.width} × {info.height} px", s.frame, s, out)
                continue
            box = s.bbox()
            if box is None:
                continue
            over = {k: v for k, v in self.rect_overflow(box, image).items() if v > self.TOLERANCE}
            if over:
                sides = ", ".join(f"{SIDES[k]} {v:.0f} px" for k, v in over.items())
                yield Finding(f"Tràn ra ngoài ảnh ({sides}); ảnh {info.width} × {info.height} px", s.frame, s)
