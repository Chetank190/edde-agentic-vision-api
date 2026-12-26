from ._paths import resource_path
from .discipline_rules_engine import load_rules_spec, classify_locked_discipline


def load_rules(path: str = ""):
    # edde-vision: EDDE's default "lib/discipline_rules_spec.json" is relative to the working
    # directory, so a run started outside edde-api's root lost the locked rules (PORTED.md).
    return load_rules_spec(path or str(resource_path("lib", "discipline_rules_spec.json")))


def classify_rules(description: str, drawing_number: str, spec: dict):
    return classify_locked_discipline(description, drawing_number, spec)
