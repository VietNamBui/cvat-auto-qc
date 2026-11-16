from qc.model import Finding
from qc.rules.base import Rule


class MissingRequiredAttr(Rule):
    """Mọi attribute (trừ checkbox) phải được chọn: giá trị rỗng, unknown, unset hoặc none là chưa chọn."""

    id = "MISSING_REQUIRED_ATTR"
    UNSET_VALUES = ("", "unknown", "unset", "none")

    def check(self, job, ctx):
        # Data check, no algorithm: CVAT always fills a default value, so a neutral default
        # such as "unknown" is how a forgotten attribute shows up. Checkboxes are never unset.
        unset = {v.strip().lower() for v in self.UNSET_VALUES}
        for s in ctx.shapes():
            spec = job.labels.get(s.label)
            if spec is None:
                continue
            missing = [name for name, a in spec.attributes.items() if a.input_type != "checkbox"
                       and (s.attributes.get(name) is None or s.attributes[name].strip().lower() in unset)]
            if missing:
                yield Finding(f"Còn trống: {', '.join(missing)}", s.frame, s)
