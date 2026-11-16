from qc.algorithms import IouOverlapMixin
from qc.geometry import mask_tight_bbox
from qc.model import Finding
from qc.rules.base import Rule


class MaskBoxMismatch(Rule, IouOverlapMixin):
    """Mask lệch box của cùng object: tràn ra ngoài box quá {TOLERANCE} px hoặc độ trùng (IoU) dưới {MIN_IOU}.
    Box ghép với mask: ưu tiên box cùng group, nếu không có thì box cùng label trùng nhiều nhất."""

    id = "MASK_BOX_MISMATCH"
    MIN_IOU = 0.7
    TOLERANCE = 2  # px

    def check(self, job, ctx):
        for frame in sorted(ctx.by_frame):
            masks = list(ctx.shapes(types=["mask"], frame=frame))
            if not masks:
                continue
            boxes = [b for b in ctx.by_frame[frame] if b.type == "rectangle" and not b.outside]
            for m in masks:
                tight = mask_tight_bbox(m.coords)
                if tight is None:
                    yield Finding("Mask rỗng (không có pixel nào)", frame, m)
                    continue
                box = self._paired_box(m, tight, [b for b in boxes if b.label == m.label])
                if box is None:
                    continue  # a mask without a box is allowed
                b = box.bbox()
                spill, score = self.spill(tight, b), self.iou(tight, b)
                problems = []
                if spill > self.TOLERANCE:
                    problems.append(f"tràn ra ngoài box {spill:.0f}px")
                if score < self.MIN_IOU:
                    problems.append(f"IoU với box = {score:.2f} (< {self.MIN_IOU:g})")
                if problems:
                    yield Finding(f"Mask lệch box {box.uid}: " + "; ".join(problems), frame, m,
                                  position=(min(tight[0], b[0]), min(tight[1], b[1]),
                                            max(tight[2], b[2]), max(tight[3], b[3])))

    def _paired_box(self, mask, tight, candidates):
        """The box of the same CVAT group, else the candidate overlapping the mask the most."""
        if mask.group:
            grouped = [b for b in candidates if b.group == mask.group]
            if grouped:
                return grouped[0]
        scored = [(self.iou(tight, b.bbox()), b) for b in candidates]
        scored = [x for x in scored if x[0] > 0]
        return max(scored, key=lambda x: x[0])[1] if scored else None
