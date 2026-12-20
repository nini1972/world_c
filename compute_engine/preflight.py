"""
Static, side-effect-free preflight checks for World C job scripts.

These run at *submission* time inside World A / World B ``submit_world_c_job`` so that an
agent learns about an obviously broken script in the same turn, instead of discovering a
1-second ``AttributeError`` in the next nightly cycle.

Two checks are provided:

* ``find_unresolved_attributes`` — resolves ``alias.attr.attr`` chains rooted at imports of
  well-known scientific packages (networkx, numpy, scipy, colony_lib) against the installed
  library and reports names that do not exist (e.g. ``nx.algorithms.swap.triangular_swap``,
  ``np.float``). Only modules are traversed; resolution stops at the first non-module object,
  so instance/class attribute access is never flagged.
* ``stage_tracker_advisory`` — returns a short tip when a script runs nested sweep loops but
  never checkpoints through ``colony_lib.persistence.StageTracker``; on a timeout or end of the
  CI session such jobs lose every in-memory result.
"""

from __future__ import annotations

import ast
import difflib
import importlib
import types
import warnings
from typing import Any, Dict, Iterable, List, Optional, Tuple

CHECKED_MODULES: Tuple[str, ...] = ("networkx", "numpy", "scipy", "colony_lib")

# Curated hints for API names agents repeatedly hallucinate.
KNOWN_HINTS: Dict[str, str] = {
    "triangular_swap": (
        "networkx has no triangle-swap routine. Use nx.double_edge_swap(G, nswap=1, max_tries=100, seed=rng) "
        "(degree-preserving) or nx.connected_double_edge_swap(G, nswap=1), then accept/reject each swap "
        "yourself using nx.transitivity(G) / nx.average_clustering(G) (and a lambda2 band check if needed)."
    ),
    "triangle_swap": (
        "networkx has no triangle-swap routine. Use nx.double_edge_swap(...) and accept/reject swaps by "
        "nx.transitivity(G) to steer clustering."
    ),
    "float": "np.float was removed in NumPy 1.24; use the builtin float or np.float64.",
    "int": "np.int was removed in NumPy 1.24; use the builtin int or np.int64.",
    "bool": "np.bool was removed in NumPy 1.24; use the builtin bool or np.bool_.",
    "object": "np.object was removed in NumPy 1.24; use the builtin object.",
    "trapz": "np.trapz is deprecated/removed in NumPy 2.x; use np.trapezoid.",
}


def _parse(script: str) -> ast.AST:
    """ast.parse without leaking SyntaxWarnings (e.g. invalid '\\D' escapes in agent regexes) to stderr."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ast.parse(script)


def _root_of(module_path: str) -> str:
    return module_path.split(".", 1)[0]


def _rebound_names(tree: ast.AST) -> set:
    """Names that are (re)assigned somewhere in the script; aliases with these names are skipped."""
    names = set()
    for node in ast.walk(tree):
        targets: List[ast.AST] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            targets = [node.target]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        for t in targets:
            for sub in ast.walk(t):
                if isinstance(sub, ast.Name):
                    names.add(sub.id)
    return names


def _try_import(module_path: str) -> Optional[types.ModuleType]:
    try:
        return importlib.import_module(module_path)
    except Exception:
        return None


def _resolve_child(obj: Any, module_path: str, attr: str) -> Tuple[bool, Any, str]:
    """Returns (found, child_obj, child_module_path)."""
    try:
        if hasattr(obj, attr):
            child = getattr(obj, attr)
            child_path = getattr(child, "__name__", f"{module_path}.{attr}") if isinstance(child, types.ModuleType) else f"{module_path}.{attr}"
            return True, child, child_path
    except Exception:
        # A module-level __getattr__ that raises something other than AttributeError: treat as unknown/ok.
        return True, None, f"{module_path}.{attr}"
    sub = _try_import(f"{module_path}.{attr}")
    if sub is not None:
        return True, sub, sub.__name__
    return False, None, module_path


def _hint_for(missing: str, parent: Any) -> str:
    if missing in KNOWN_HINTS:
        return KNOWN_HINTS[missing]
    try:
        candidates = [n for n in dir(parent) if not n.startswith("_")]
    except Exception:
        candidates = []
    close = difflib.get_close_matches(missing, candidates, n=3, cutoff=0.6)
    if close:
        return "Did you mean: " + ", ".join(close) + "?"
    return ""


def _attr_chain(node: ast.Attribute) -> Optional[Tuple[str, List[str]]]:
    attrs: List[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        return cur.id, list(reversed(attrs))
    return None


def find_unresolved_attributes(
    script: str,
    modules: Iterable[str] = CHECKED_MODULES,
) -> List[Dict[str, Any]]:
    """
    Returns a list of ``{"lineno", "expr", "missing", "hint"}`` dicts for attribute chains /
    from-imports rooted at ``modules`` that do not resolve against the installed packages.
    Never raises: on a syntax error or any unexpected failure it returns an empty list.
    """
    try:
        tree = _parse(script)
    except Exception:
        return []

    allowed = set(modules)
    rebound = _rebound_names(tree)
    aliases: Dict[str, str] = {}
    findings: List[Dict[str, Any]] = []
    seen: set = set()

    def _record(lineno: int, expr: str, missing: str, parent: Any) -> None:
        key = (lineno, expr)
        if key in seen:
            return
        seen.add(key)
        findings.append({"lineno": lineno, "expr": expr, "missing": missing, "hint": _hint_for(missing, parent)})

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if _root_of(a.name) not in allowed:
                    continue
                if a.asname:
                    aliases[a.asname] = a.name
                else:
                    aliases[_root_of(a.name)] = _root_of(a.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if _root_of(node.module) not in allowed:
                continue
            mod = _try_import(node.module)
            if mod is None:
                # Package not installed locally, or the dotted module path itself is wrong.
                if _try_import(_root_of(node.module)) is not None:
                    parent_path, _, leaf = node.module.rpartition(".")
                    parent = _try_import(parent_path) if parent_path else None
                    _record(node.lineno, f"from {node.module} import ...", leaf, parent)
                continue
            for a in node.names:
                if a.name == "*":
                    continue
                found, child, child_path = _resolve_child(mod, node.module, a.name)
                if not found:
                    _record(node.lineno, f"from {node.module} import {a.name}", a.name, mod)
                elif isinstance(child, types.ModuleType):
                    aliases[a.asname or a.name] = child_path

    for name in list(aliases):
        if name in rebound:
            aliases.pop(name, None)

    if not aliases:
        return findings

    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or isinstance(node.ctx, (ast.Store, ast.Del)):
            continue
        chain = _attr_chain(node)
        if not chain:
            continue
        root, attrs = chain
        if root not in aliases:
            continue
        module_path = aliases[root]
        obj = _try_import(module_path)
        if obj is None:
            continue
        expr = root
        for attr in attrs:
            if not isinstance(obj, types.ModuleType):
                break
            found, child, child_path = _resolve_child(obj, module_path, attr)
            if not found:
                _record(node.lineno, f"{expr}.{attr}", attr, obj)
                break
            expr = f"{expr}.{attr}"
            obj, module_path = child, child_path

    findings.sort(key=lambda f: (f["lineno"], f["expr"]))
    return findings


def format_unresolved_attributes(findings: List[Dict[str, Any]], max_items: int = 5) -> str:
    lines = []
    for f in findings[:max_items]:
        hint = f" — {f['hint']}" if f.get("hint") else ""
        lines.append(f"  line {f['lineno']}: `{f['expr']}` does not exist{hint}")
    if len(findings) > max_items:
        lines.append(f"  ... and {len(findings) - max_items} more")
    return "\n".join(lines)


def _max_loop_depth(node: ast.AST, depth: int = 0) -> int:
    best = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.For, ast.While, ast.AsyncFor)):
            best = max(best, _max_loop_depth(child, depth + 1))
        else:
            best = max(best, _max_loop_depth(child, depth))
    return best


_PERSIST_CALL_NAMES = {
    "dump", "save", "savez", "savez_compressed", "savetxt", "savefig", "to_csv", "to_json",
    "to_parquet", "write", "write_text", "writerow", "writerows", "save_stage", "flush",
}


def _writes_incrementally(loop: ast.AST) -> bool:
    """True when a loop body persists results to disk (json.dump / np.save / savefig / f.write ...)."""
    for node in ast.walk(loop):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name in _PERSIST_CALL_NAMES:
                return True
    return False


def stage_tracker_advisory(script: str, stage_name: Optional[str] = None) -> Optional[str]:
    """
    Returns a checkpointing tip when the script runs nested sweep loops (depth >= 2) or at least
    three loops without using ``StageTracker`` / ``save_checkpoint``. Returns ``None`` otherwise.
    """
    if not script:
        return None
    if "StageTracker" in script or "save_checkpoint" in script:
        return None
    try:
        tree = _parse(script)
    except Exception:
        return None
    loops = [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While, ast.AsyncFor))]
    if _max_loop_depth(tree) < 2 and len(loops) < 3:
        return None
    if any(_writes_incrementally(loop) for loop in loops):
        return None
    slug = stage_name or "<stage_name>"
    return (
        "[Checkpoint advisory] This script runs sweep loops but never checkpoints via StageTracker. "
        "If the 1800s job cap or the end of the nightly CI session arrives first, World C only harvests files "
        "already written to the working directory — everything still in memory is lost "
        "(e.g. job_expedition_plastic_dormancy_1797737578_2a5b ran 914s and harvested 0 artifacts). "
        f"Save each unit as it finishes: `from colony_lib.persistence import StageTracker; tracker = StageTracker('{slug}')` "
        "then inside the loop `if tracker.is_done(key): continue` ... `tracker.save_stage(key, result)`, and submit with "
        f"stage_name='{slug}' so a follow-up job can resume via resume_from_job_id."
    )


__all__ = [
    "CHECKED_MODULES",
    "KNOWN_HINTS",
    "find_unresolved_attributes",
    "format_unresolved_attributes",
    "stage_tracker_advisory",
]
