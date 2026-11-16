from qc.algorithms import IouOverlapMixin
from qc.geometry import bbox_area
from qc.model import Finding
from qc.rules.base import Rule


class DuplicateBox(Rule, IouOverlapMixin):
    """Hai object cùng label, cùng kiểu, trùng nhau (IoU) từ {IOU_THRESHOLD} trở lên trên một frame: object thứ hai là bản vẽ thừa."""

    id = "DUPLICATE_BOX"
    IOU_THRESHOLD = 0.95

    def check(self, job, ctx):
        for frame in sorted(ctx.by_frame):
            visible = list(ctx.shapes(frame=frame))
            for i, a in enumerate(visible):
                for b in visible[i + 1:]:
                    if a.label == b.label and a.type == b.type and self._same_place(a, b):
                        yield Finding(f"{b.type} '{b.label}' trùng với object {a.uid} (IoU >= {self.IOU_THRESHOLD:g})",
                                      frame, b)

    def _same_place(self, a, b) -> bool:
        if a.type == "tag":
            return True  # the same tag twice on one frame
        ba, bb = a.bbox(), b.bbox()
        if ba is None or bb is None:
            return False
        if bbox_area(ba) == 0 or bbox_area(bb) == 0:  # points / flat shapes: same coordinates
            return all(abs(x - y) < 1e-6 for x, y in zip(ba, bb))
        return self.iou(ba, bb) >= self.IOU_THRESHOLD
