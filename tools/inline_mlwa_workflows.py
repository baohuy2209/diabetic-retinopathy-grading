"""Generate 100% standalone single-file workflows/mlwa/06..15.py from tools/mlwa_drivers + shared modules."""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
DRIVERS_DIR = ROOT / "tools" / "mlwa_drivers"
WORKFLOWS_DIR = ROOT / "workflows" / "mlwa"
LOCAL_ROOTS = {"experiments", "models", "losses", "data", "evaluation", "training", "utils", "config", "paths"}

# Third-party top-level module names already imported in Section 3 Master Imports of Notebook 06
MASTER_IMPORTED_TOP_LEVELS = {
    "albumentations",
    "cv2",
    "matplotlib",
    "numpy",
    "pandas",
    "PIL",
    "scipy",
    "sklearn",
    "torch",
    "torchvision",
    "tqdm",
}

SECTION_GROUPS_06: List[Tuple[str, Sequence[str]]] = [
    (
        "## 7. Scientific Constants and Configuration Contracts",
        ("experiments.mlwa.constants", "experiments.mlwa.config", "experiments.mlwa.plan", "experiments.mlwa.registry"),
    ),
    (
        "## 8. Archive Staging and Asset Resolution Helpers",
        ("experiments.mlwa.data_contract",),
    ),
    (
        "## 9. Existing Model Architectures and Training Objectives",
        (
            "models.fusion",
            "losses.qwk",
            "losses.ordinal",
            "models.heads.clm",
            "models.heads.coral",
            "models.heads.corn",
            "models.heads.softmax",
            "models.attention.cbam",
            "models.attention.non_local",
            "models.attention.quadrant_tokens",
            "models.streams.global_context",
            "models.streams.local_mil",
            "experiments.mlwa.models_adapters",
            "experiments.mlwa.objectives",
        ),
    ),
    (
        "## 10. Existing Preprocessing and Dataset Definitions",
        (
            "data.fov",
            "data.registry",
            "data.metadata",
            "data.patches",
            "data.preprocessing",
            "data.transforms",
            "utils.logging",
            "data.datasets",
        ),
    ),
    (
        "## 11. Existing Evaluation and Trainer Definitions",
        ("experiments.mlwa.evaluator", "experiments.mlwa.decoders", "experiments.mlwa.trainer", "experiments.mlwa.runner_utils"),
    ),
]


def _module_to_path(module_name: str, repo_root: Path = ROOT) -> Optional[Path]:
    parts = module_name.split(".")
    py_path = repo_root.joinpath(*parts).with_suffix(".py")
    if py_path.is_file():
        return py_path
    pkg_init = repo_root.joinpath(*parts, "__init__.py")
    if pkg_init.is_file():
        return pkg_init
    return None


def _extract_local_imports(source: str) -> List[str]:
    tree = ast.parse(source)
    mods: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in LOCAL_ROOTS:
                mods.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in LOCAL_ROOTS:
                    mods.add(alias.name)
    return sorted(mods)


def resolve_transitive_closure(driver_path: Path, repo_root: Path = ROOT) -> List[Tuple[str, Path]]:
    """Return minimal dependency modules in topological (dependencies-first) order."""
    visited: Set[str] = set()
    ordered: List[Tuple[str, Path]] = []

    def _dfs(mod_name: str) -> None:
        if mod_name in visited:
            return
        visited.add(mod_name)
        mod_path = _module_to_path(mod_name, repo_root=repo_root)
        if mod_path is None:
            raise FileNotFoundError(f"Cannot resolve local dependency '{mod_name}' from {driver_path}")
        src = mod_path.read_text(encoding="utf-8-sig")
        for dep in _extract_local_imports(src):
            _dfs(dep)
        ordered.append((mod_name, mod_path))

    driver_src = driver_path.read_text(encoding="utf-8-sig")
    for dep in _extract_local_imports(driver_src):
        _dfs(dep)
    return ordered


def _rewrite_source_standalone(
    source: str,
    drop_main_def: bool = False,
    drop_if_main: bool = True,
    strip_master_third_party: bool = False,
) -> str:
    """Strip __future__ annotations and local imports cleanly via AST spans."""
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    replacements: List[Tuple[int, int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".")[0]
            is_local = node.module == "__future__" or root_pkg in LOCAL_ROOTS
            is_master_3p = strip_master_third_party and (root_pkg in MASTER_IMPORTED_TOP_LEVELS) and (node.col_offset == 0)
            if is_local or is_master_3p:
                assert node.end_lineno is not None
                indent = lines[node.lineno - 1][: node.col_offset]
                alias_lines = [
                    f"{indent}{a.asname} = {a.name}\n"
                    for a in node.names
                    if a.asname and a.name != "*" and is_local
                ]
                replacements.append((node.lineno, node.end_lineno, "".join(alias_lines)))
        elif isinstance(node, ast.Import):
            local_names = [a for a in node.names if a.name.split(".")[0] in LOCAL_ROOTS]
            if local_names:
                assert node.end_lineno is not None
                if len(local_names) != len(node.names):
                    raise ValueError(f"Mixed local & stdlib import on line {node.lineno}; split them cleanly.")
                replacements.append((node.lineno, node.end_lineno, ""))
            elif strip_master_third_party and node.col_offset == 0:
                if all(a.name.split(".")[0] in MASTER_IMPORTED_TOP_LEVELS for a in node.names):
                    assert node.end_lineno is not None
                    replacements.append((node.lineno, node.end_lineno, ""))

    for node in tree.body:
        if drop_if_main and isinstance(node, ast.If):
            seg = ast.get_source_segment(source, node.test) or ""
            if "__name__" in seg and "__main__" in seg:
                assert node.end_lineno is not None
                replacements.append((node.lineno, node.end_lineno, ""))
        if drop_main_def and isinstance(node, ast.FunctionDef) and node.name == "main":
            assert node.end_lineno is not None
            replacements.append((node.lineno, node.end_lineno, ""))

    replacements.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for start_ln, end_ln, repl_text in replacements:
        repl_lines = repl_text.splitlines(keepends=True) if repl_text else []
        lines[start_ln - 1 : end_ln] = repl_lines

    text = "".join(lines)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip("\n") + "\n"


def _split_constants_for_sections(constants_src: str) -> Tuple[str, str]:
    """Split experiments.mlwa.constants into (scientific_constants_part, runtime_path_part)."""
    marker = "def is_colab_runtime("
    idx = constants_src.find(marker)
    if idx == -1:
        raise ValueError("Expected def is_colab_runtime(...) inside experiments/mlwa/constants.py")
    sci_part = constants_src[:idx].rstrip() + "\n"
    path_part = constants_src[idx:].lstrip()
    return sci_part, path_part


def _split_driver_cells(driver_source: str) -> List[Tuple[str, str]]:
    """Split percent-cell script into [(cell_tag, body), ...]."""
    chunks = re.split(r"^# %%([ \t]*(?:\[[^\]]+\])?)[ \t]*\n", driver_source, flags=re.MULTILINE)
    out: List[Tuple[str, str]] = []
    for marker, body in zip(chunks[1::2], chunks[2::2]):
        out.append((marker.strip(), body.strip("\n")))
    return out


def _render_sectioned_notebook06(driver_path: Path, cells: List[Tuple[str, str]], deps: List[Tuple[str, Path]]) -> str:
    """Render Notebook 06 using the explicit 15-section layout with zero early third-party imports."""
    dep_map: Dict[str, Path] = dict(deps)
    const_src = _rewrite_source_standalone(
        dep_map["experiments.mlwa.constants"].read_text(encoding="utf-8-sig"),
        drop_main_def=False,
        drop_if_main=True,
        strip_master_third_party=True,
    )
    sci_const_src, path_const_src = _split_constants_for_sections(const_src)

    parts: List[str] = []
    emitted: Set[str] = set()
    for tag, body in cells:
        if tag == "[embedded-runtime-paths]":
            parts.append(f"# %%\n{path_const_src}")
            continue
        if tag == "[embedded-modules]":
            for sec_heading, sec_mods in SECTION_GROUPS_06:
                parts.append(f"# %% [markdown]\n# {sec_heading}\n")
                for mod_name in sec_mods:
                    if mod_name not in dep_map:
                        continue
                    emitted.add(mod_name)
                    if mod_name == "experiments.mlwa.constants":
                        clean_mod = sci_const_src
                    else:
                        clean_mod = _rewrite_source_standalone(
                            dep_map[mod_name].read_text(encoding="utf-8-sig"),
                            drop_main_def=(mod_name == "experiments.mlwa.plan"),
                            drop_if_main=True,
                            strip_master_third_party=True,
                        )
                    parts.append(f"# %% [markdown]\n# ### Module `{mod_name}`\n")
                    parts.append(f"# %%\n{clean_mod}")
            # Emit any remaining ungrouped transitive deps if added later
            leftovers = [m for m, _ in deps if m not in emitted]
            if leftovers:
                parts.append("# %% [markdown]\n# ### Additional Shared Dependencies\n")
                for mod_name in leftovers:
                    clean_mod = _rewrite_source_standalone(
                        dep_map[mod_name].read_text(encoding="utf-8-sig"),
                        drop_main_def=(mod_name == "experiments.mlwa.plan"),
                        drop_if_main=True,
                        strip_master_third_party=True,
                    )
                    parts.append(f"# %% [markdown]\n# ### Module `{mod_name}`\n")
                    parts.append(f"# %%\n{clean_mod}")
            continue
        if tag == "[markdown]":
            # Drop the placeholder Section 7-11 markdown header right before [embedded-modules]
            if body.startswith("# ## 7–11. Embedded Domain Modules"):
                continue
            parts.append(f"# %% [markdown]\n{body}\n")
        else:
            clean_body = _rewrite_source_standalone(body, drop_main_def=False, drop_if_main=False)
            parts.append(f"# %%\n{clean_body}")

    rendered = "\n".join(parts).rstrip() + "\n"
    compile(rendered, str(driver_path.name), "exec")
    return rendered


def render_standalone_script(driver_path: Path, repo_root: Path = ROOT) -> str:
    """Build complete standalone percent-cell Python script for a single MLWA workflow."""
    driver_src = driver_path.read_text(encoding="utf-8-sig")
    cells = _split_driver_cells(driver_src)
    if len(cells) < 4:
        raise ValueError(f"Expected >= 4 percent cells in driver {driver_path}, found {len(cells)}")

    deps = resolve_transitive_closure(driver_path, repo_root=repo_root)
    if any(tag in ("[embedded-runtime-paths]", "[embedded-modules]") for tag, _ in cells):
        return _render_sectioned_notebook06(driver_path, cells, deps)

    parts: List[str] = []
    _, title_body = cells[0]
    parts.append(
        "# %% [markdown]\n"
        f"{title_body}\n"
        "# \n"
        "# > **Standalone Single-File Notebook**: All required modules are embedded directly below. "
        "Upload only this `.ipynb` file to Google Colab and run all cells (`Runtime -> Run all`); "
        "no repository clone or zip bundle is required.\n"
    )
    parts.append("# %%\nNOTEBOOK_CODE_SHA256 = '0000000000000000000000000000000000000000000000000000000000000000'\n")
    _, setup_body = cells[2]
    parts.append(f"# %%\n{setup_body}\n")
    parts.append(
        "# %% [markdown]\n"
        f"# ## Embedded Standalone Implementation ({len(deps)} self-contained modules)\n"
    )
    for mod_name, mod_path in deps:
        raw_mod = mod_path.read_text(encoding="utf-8-sig")
        clean_mod = _rewrite_source_standalone(
            raw_mod,
            drop_main_def=(mod_name == "experiments.mlwa.plan"),
            drop_if_main=True,
        )
        parts.append(f"# %% [markdown]\n# ### Module `{mod_name}`\n")
        parts.append(f"# %%\n{clean_mod}")

    parts.append("# %% [markdown]\n# ## Experiment Workflow & Entry Points\n")
    for tag, body in cells[3:]:
        if tag == "[markdown]":
            parts.append(f"# %% [markdown]\n{body}\n")
        else:
            clean_body = _rewrite_source_standalone(body, drop_main_def=False, drop_if_main=False)
            parts.append(f"# %%\n{clean_body}")

    rendered = "\n".join(parts).rstrip() + "\n"
    compile(rendered, str(driver_path.name), "exec")
    return rendered


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if any standalone 06-15 workflow is out of date.")
    args = parser.parse_args(argv)

    drivers = sorted(p for p in DRIVERS_DIR.glob("*.py") if p.name[:2] >= "06")
    if len(drivers) != 10:
        raise RuntimeError(f"Expected 10 MLWA journal drivers (06..15) in {DRIVERS_DIR}, found {len(drivers)}")

    for drv in drivers:
        dest = WORKFLOWS_DIR / drv.name
        new_src = render_standalone_script(drv, repo_root=ROOT)
        if args.check:
            if not dest.is_file():
                raise ValueError(f"Missing standalone workflow: {dest}")
            old_src = dest.read_text(encoding="utf-8-sig")
            norm_old = re.sub(r"^NOTEBOOK_CODE_SHA256 = '[0-9a-f]{64}'$", "NOTEBOOK_CODE_SHA256 = '<HASH>'", old_src, flags=re.M)
            norm_new = re.sub(r"^NOTEBOOK_CODE_SHA256 = '[0-9a-f]{64}'$", "NOTEBOOK_CODE_SHA256 = '<HASH>'", new_src, flags=re.M)
            if norm_old != norm_new:
                raise ValueError(f"Out-of-date standalone workflow: {dest}")
        else:
            dest.write_text(new_src, encoding="utf-8", newline="\n")
            print(f"Inlined standalone: {dest.name} ({len(new_src.splitlines())} lines)")

    print(f"Checked/generated {len(drivers)} standalone MLWA workflows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
