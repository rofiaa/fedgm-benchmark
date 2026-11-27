"""Project boundary (2026-11-19): Fed-GenMatch is the grant-funded project, FedDSM a side
project; everything else in src/ is the shared core (datasets, harness, baselines,
privacy metrics) that both use.

Rules, checked statically on every import in src/ (including imports inside functions):
  - the shared core imports neither project;
  - a project does not import the other project.
experiments/ scripts may import both (comparison tables are cross-project).

A new module is shared by default; add it to a project below when it belongs to one.
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

PROJECTS = {
    "fedgm": {"src.estimators.fedgm", "src.estimators.fedgm_select",
              "src.privacy.fedgm_attacks"},
    # flex_outcome: centralized references for FedDSM (DSM-RF = FedDSM's matching step)
    "feddsm": {"src.estimators.feddsm", "src.estimators.flex_outcome",
               "src.privacy.feddsm_attacks"},
}


def _module(path):
    parts = path.relative_to(SRC.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imports(path):
    """Fully qualified src.* modules imported by the file (`from pkg import mod` counts
    as importing pkg.mod)."""
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
            out |= {f"{node.module}.{a.name}" for a in node.names}
    return {m for m in out if m == "src" or m.startswith("src.")}


def _owner(mod):
    for name, mods in PROJECTS.items():
        if mod in mods:
            return name
    return "shared"


def test_project_modules_exist():
    mods = {_module(p) for p in SRC.rglob("*.py")}
    missing = set().union(*PROJECTS.values()) - mods
    assert not missing, f"listed in PROJECTS but not in src/: {sorted(missing)}"


def test_import_boundary():
    bad = []
    for path in sorted(SRC.rglob("*.py")):
        mod = _module(path)
        own = _owner(mod)
        for imp in _imports(path):
            other = _owner(imp)
            if other != "shared" and other != own:
                bad.append(f"{mod} ({own}) imports {imp} ({other})")
    assert not bad, "project boundary violated:\n" + "\n".join(bad)


def test_boundary_check_catches_a_violation(tmp_path):
    f = tmp_path / "x.py"
    f.write_text("def g():\n    from src.estimators import feddsm\n")
    assert "src.estimators.feddsm" in _imports(f)
