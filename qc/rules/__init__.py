"""QC rules as classes: one class per file, all files in this folder (no sub-folders).

The file is named after the rule id (DMS_007_EYE_CORNERS -> dms_007_eye_corners.py). How rules
are classified (domain, object, part, kind of error) is not a folder: it is written in the
rule's entry in rules/rules.yaml, with the values of rules/taxonomy.yaml.

Importing this package imports every module in the folder, which registers every rule class in
Rule.registry (by `id`). A new rule only needs its file here and its entry in rules/rules.yaml.
Base class and conventions: base.py.
"""

import importlib
import pkgutil

from qc.rules.base import Rule

for _mod in pkgutil.iter_modules(__path__, prefix=__name__ + "."):
    importlib.import_module(_mod.name)

RULE_CLASSES = Rule.registry

__all__ = ["RULE_CLASSES", "Rule"]
