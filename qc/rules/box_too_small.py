from qc.algorithms import ShapeRatioMixin
from qc.model import Finding
from qc.rules.base import Rule


class BoxTooSmall(Rule, ShapeRatioMixin):
    """Box (hoặc ellipse) có chiều rộng hoặc chiều cao nhỏ hơn {MIN_WIDTH} × {MIN_HEIGHT} px (thường do click nhầm)."""

    id = "BOX_TOO_SMALL"
    MIN_WIDTH = 2  # px; ngưỡng tạm, nên đặt theo phân vị kích thước box trên dữ liệu đã gán
    MIN_HEIGHT = 2

    def check(self, job, ctx):
        for s in ctx.shapes(types=("rectangle", "ellipse")):
            box = s.bbox()
            if box is None:
                continue
            w, h = self.box_dimensions(box)
            if w < self.MIN_WIDTH or h < self.MIN_HEIGHT:
                yield Finding(f"{w:.1f} × {h:.1f} px (tối thiểu {self.MIN_WIDTH:g} × {self.MIN_HEIGHT:g})", s.frame, s)
