"""Module boundaries. In the private repository: the public core never imports a private module, lazy
imports inside functions included (lists in public/export.yaml). In any tree: every import inside the package names
a module that exists, so an exported tree cannot depend on a module it lacks."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "paper_retrieval"
EXPORT = ROOT / "public" / "export.yaml"


def _imported_modules(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            if node.level == 1 and node.module:  # from .x import y
                out.add(node.module.split(".")[0])
            elif node.level == 1:  # from . import x
                out |= {a.name for a in node.names}
            elif node.module and node.module.startswith("paper_retrieval."):
                out.add(node.module.split(".")[1])
            elif node.module == "paper_retrieval":
                out |= {a.name for a in node.names}
        elif isinstance(node, ast.Import):
            out |= {a.name.split(".")[1] for a in node.names if a.name.startswith("paper_retrieval.")}
    return out


def _export_lists() -> tuple[set[str], set[str]] | None:
    if not EXPORT.exists():
        return None  # the public tree
    import yaml

    cfg = yaml.safe_load(EXPORT.read_text())
    return set(cfg["private_modules"]), set(cfg["private_tests"])


def test_package_imports_resolve():
    modules = {p.stem for p in PKG.glob("*.py")}
    missing = {p.stem: sorted(_imported_modules(p) - modules) for p in PKG.glob("*.py")}
    assert not {k: v for k, v in missing.items() if v}, missing


def test_core_does_not_import_private_modules():
    lists = _export_lists()
    if lists is None:
        return
    private, _ = lists
    modules = {p.stem: p for p in PKG.glob("*.py")}
    assert private <= set(modules), f"listed as private but missing: {private - set(modules)}"
    bad = {name: sorted(_imported_modules(p) & private) for name, p in modules.items() if name not in private}
    assert not {k: v for k, v in bad.items() if v}, bad


def test_core_tests_do_not_import_private_modules():
    lists = _export_lists()
    if lists is None:
        return
    private, private_tests = lists
    tests = Path(__file__).resolve().parent
    bad = {p.stem: sorted(_imported_modules(p) & private) for p in tests.glob("test_*.py") if p.stem not in private_tests}
    assert not {k: v for k, v in bad.items() if v}, bad
