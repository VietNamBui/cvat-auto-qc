"""Rules as classes (qc/rules/) using the algorithm library = Python mixins (qc/algorithms/): flat folders."""

import inspect
import re
from pathlib import Path

import pytest

from qc import engine, library, rule_store
from qc.algorithms import ALGORITHMS, AlgorithmMixin, EuclideanDistanceMixin, GeometryTopologyMixin
from qc.context import CheckContext
from qc.model import Finding, FrameInfo, JobData, LabelSpec
from qc.rules import RULE_CLASSES, Rule
from qc.rules_config import RuleConfigError, load_rules
from qc.model import Point, Shape

ROOT = Path(__file__).parent.parent
RULES = ROOT / "rules"
EYE = {"14": (80, 164), "15": (100, 152), "16": (120, 148), "17": (140, 152), "18": (160, 164),
       "19": (100, 176), "20": (120, 180), "21": (140, 176)}          # one eye, lids paired (15,19) (16,20) (17,21)
FACE_SCHEMA = {"eye": LabelSpec("eye", "skeleton", sublabels=list(EYE))}


def face(move=None, occluded=()):
    pos = {**EYE, **(move or {})}
    return Shape("e1", 0, "eye", "skeleton", points=[Point(n, x, y, occluded=n in occluded) for n, (x, y) in pos.items()])
LIVE = {rid: cls for rid, cls in RULE_CLASSES.items() if cls.__module__.startswith("qc.rules.")}


def job_of(*shapes):
    return JobData(8, {0: FrameInfo(0, "f", 1280, 720)}, list(shapes), FACE_SCHEMA)


def yaml_rules():
    return {r.id: r for r in rule_store.read_rules(RULES)}


# --------------------------------------------------------------------------- conventions

def test_flat_folders_one_class_per_file_and_traits_have_no_state():
    for folder in ("qc/algorithms", "qc/rules"):
        subfolders = [p.name for p in (ROOT / folder).iterdir() if p.is_dir() and p.name != "__pycache__"]
        assert subfolders == [], f"{folder}: every file sits directly in the folder, no sub-folders"
        for path in (ROOT / folder).glob("*.py"):
            if path.name != "__init__.py":
                src = path.read_text(encoding="utf-8")
                assert len(re.findall(r"^class ", src, re.M)) == 1, f"{path}: one class per file"
    for name, trait in ALGORITHMS.items():
        assert "__init__" not in trait.__dict__, f"{name}: a trait has no constructor"
        assert trait.__name__.endswith("Mixin"), name
        src = inspect.getsource(trait)
        assert not re.search(r"self\.\w+\s*=[^=]", src), f"{name}: a trait stores nothing in self"


def test_method_names_are_unique_across_traits():
    """Two traits with the same method name would silently shadow each other in a rule."""
    owner = {}
    for name, trait in ALGORITHMS.items():
        for attr, value in trait.__dict__.items():
            if (callable(value) or isinstance(value, staticmethod)) and not attr.startswith("__"):
                assert attr not in owner, f"'{attr}' defined in both {owner[attr]} and {name}"
                owner[attr] = name


def test_rule_files_match_the_yaml():
    """Every live rule class has its YAML entry and lives in qc/rules/<id>.py."""
    rules = yaml_rules()
    assert set(LIVE) == set(rules), {"no YAML": set(LIVE) - set(rules), "no class": set(rules) - set(LIVE)}
    for rid, cls in LIVE.items():
        want = f"qc.rules.{rid.lower()}"
        assert cls.__module__ == want, f"{rid}: file should be {want.replace('.', '/')}.py"
        assert re.sub(r"_", "", rid.lower()) == cls.__name__.lower(), f"{rid}: class name {cls.__name__}"


def test_every_rule_runs_and_describes_itself():
    job = job_of(face(), face(move={"14": (40, 41), "18": (20, 41)}, occluded=("15",)))
    for rid, cls in LIVE.items():
        list(cls().run(job, CheckContext(job, set(), False)))     # wrong arguments -> error here
        assert all(a in ALGORITHMS for a in cls.algorithms()), rid  # [] = pure data check
        text = cls.describe()
        assert text and "{" not in text, rid


# --------------------------------------------------------------------------- behaviour

def test_docstring_shows_the_real_thresholds():
    assert "nhỏ hơn 2 × 2 px" in RULE_CLASSES["BOX_TOO_SMALL"].describe()
    assert "0.95" in RULE_CLASSES["DUPLICATE_BOX"].describe()


def test_not_applicable_without_its_label():
    rules = [r.model_copy(update={"enabled": True}) for r in load_rules(RULES / "rules.yaml")
             if r.id == "DMS_007_EYE_CORNERS"]
    res = engine.run(JobData(1, {0: FrameInfo(0, "f", 10, 10)}, [], {}), rules)
    assert res.rules_not_applicable == ["DMS_007_EYE_CORNERS"]


def test_a_rule_can_use_two_algorithms_and_its_own_exceptions():
    """Example of the pattern: half-closed eye = some lid pairs touch, others not (2 algorithms + 1 exception)."""

    class TouchMixin(AlgorithmMixin):           # a local algorithm (no `name`: not registered in the library)
        @staticmethod
        def all_or_none(values):
            values = list(values)
            return all(values) or not any(values)

    class EyeClosedPartialDemo(Rule, EuclideanDistanceMixin, TouchMixin):
        """Mắt: 3 cặp mí (15,19), (16,20), (17,21) cùng trùng hoặc cùng tách; bỏ qua khi đeo kính."""
        EPS = 1.0

        def check(self, job, ctx):
            for s in self.skeletons(ctx, "eye"):
                if s.attributes.get("glasses") == "true":       # exception of this rule only
                    continue
                xy = self.points_xy(s)
                touching = [self.euclidean(xy[str(a)], xy[str(b)]) <= self.EPS for a, b in [(15, 19), (16, 20), (17, 21)]]
                if not self.all_or_none(touching):              # method of the second mixin
                    yield Finding("Nhắm mắt nửa vời", s.frame, s)

    half = face(move={"15": EYE["19"]})                          # one pair touches, two do not
    with_glasses = face(move={"15": EYE["19"]})
    with_glasses.attributes["glasses"] = "true"
    job = job_of(half, with_glasses)
    found = list(EyeClosedPartialDemo().run(job, CheckContext(job, set(), False)))
    assert len(found) == 1 and found[0].shape is half
    assert EyeClosedPartialDemo.algorithms() == ["euclidean_distance"]
    assert "EyeClosedPartialDemo" not in str(RULE_CLASSES)        # no id -> not registered


def test_bad_rule_classes_are_rejected():
    with pytest.raises(TypeError, match="check"):
        class NoCheck(Rule, GeometryTopologyMixin):              # noqa: F841
            """x"""
            id = "NO_CHECK_DEMO"
    with pytest.raises(ValueError, match="VIẾT_HOA"):
        class BadId(Rule, GeometryTopologyMixin):                # noqa: F841
            """x"""
            id = "bad_id"

            def check(self, job, ctx):
                return []
    with pytest.raises(TypeError, match="hằng số không có"):
        class BadDoc(Rule, GeometryTopologyMixin):               # noqa: F841
            """Ngưỡng {NOPE} px"""
            id = "BAD_DOC_DEMO"

            def check(self, job, ctx):
                return []
    with pytest.raises(ValueError, match="2 lần"):
        class Again(Rule, GeometryTopologyMixin):                # noqa: F841
            """x"""
            id = "DMS_007_EYE_CORNERS"

            def check(self, job, ctx):
                return []
    assert RULE_CLASSES["DMS_007_EYE_CORNERS"].__name__ == "Dms007EyeCorners"


@pytest.mark.parametrize("body, expected", [
    ("- id: DMS_007_EYE_CORNERS\n  pairs: [[1, 2]]\n", "tham số và ngưỡng"),
    ("- id: OUT_OF_IMAGE\n  template: point_in_polygon\n", "không dùng 'template'"),
    ("- id: NO_SUCH_RULE\n", "không có class rule"),
])
def test_yaml_only_carries_metadata(tmp_path, body, expected):
    (tmp_path / "r.yaml").write_text("rules:\n" + "\n".join("  " + x for x in body.splitlines()) + "\n",
                                     encoding="utf-8")
    with pytest.raises(RuleConfigError, match=expected):
        load_rules(tmp_path / "r.yaml")


def test_library_reads_algorithms_and_text_from_the_class():
    lib = library.build(RULES)
    rules = {r["id"]: r for r in lib["rules"]}
    nose = rules["DMS_006_NOSE_ORDER"]
    assert nose["code"] == "qc/rules/dms_006_nose_order.py · Dms006NoseOrder"
    assert nose["algorithms"] == ["geometry_topology", "angle_vector"]
    assert nose["check"] == RULE_CLASSES["DMS_006_NOSE_ORDER"].describe()
    algos = {a["id"]: a for a in lib["algorithms"]}
    assert "DMS_006_NOSE_ORDER" in algos["geometry_topology"]["rules"]
    assert rules["OUT_OF_IMAGE"]["algorithms"] == ["point_in_polygon"]
    assert rules["MISSING_REQUIRED_ATTR"]["algorithms"] == [] and rules["MISSING_REQUIRED_ATTR"]["algorithm"] is None
    assert rules["OUT_OF_IMAGE"]["code"] == "qc/rules/out_of_image.py · OutOfImage"
