"""
Static, side-effect-free preflight checks for World C job scripts.

These run at *submission* time inside World A / World B ``submit_world_c_job`` so that an
agent learns about an obviously broken script in the same turn, instead of discovering a
1-second ``AttributeError`` in the next nightly cycle.

Three checks are provided:

* ``find_unresolved_attributes`` — resolves ``alias.attr.attr`` chains rooted at imports of
  well-known scientific packages (networkx, numpy, scipy, colony_lib) against the installed
  library and reports names that do not exist (e.g. ``nx.algorithms.swap.triangular_swap``,
  ``np.float``). Only modules are traversed; resolution stops at the first non-module object,
  so instance/class attribute access is never flagged.
* ``find_top_level_use_before_def`` — detects module-scope references to names defined later
  at module scope (e.g. ``TAG = 'smoke' if SMOKE else 'full'`` before ``SMOKE = False``), which
  pass ``py_compile`` / ``ast.parse`` but fail immediately with ``NameError`` at runtime.
* ``stage_tracker_advisory`` — returns a short tip when a script runs nested sweep loops but
  never checkpoints through ``colony_lib.persistence.StageTracker``; on a timeout or end of the
  CI session such jobs lose every in-memory result.
"""

from __future__ import annotations

import ast
import builtins
import difflib
import importlib
import types
import warnings
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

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
    "to_parquet", "write", "write_text", "writerow", "writerows", "save_stage", "save_slice",
    "record_stage", "mark_done", "save_artifact", "save_checkpoint", "export_npz", "flush",
}


def _writes_incrementally(loop: ast.AST) -> bool:
    """True when a loop body persists results to disk (json.dump / np.save / savefig / StageTracker.save_stage ...)."""
    for node in ast.walk(loop):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name in _PERSIST_CALL_NAMES:
                return True
    return False


def _uses_streaming_stage_helper(tree: ast.AST) -> bool:
    """True when script delegates iteration to StageTracker.run_sweep(...) or StageTracker.iter_sweep(...)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("iter_sweep",):
                return True
            if node.func.attr == "run_sweep" and not isinstance(node.func.value, ast.Name):
                return True
            if node.func.attr == "run_sweep" and isinstance(node.func.value, ast.Name):
                # Distinguish tracker.run_sweep(...) from user-defined run_sweep(...) function
                return True
    return False


_POOL_EXECUTOR_NAMES = {
    "Pool", "ThreadPool", "ProcessPoolExecutor", "ThreadPoolExecutor",
}


def _has_monolithic_pool_map(tree: ast.AST) -> bool:
    """True when script imports/uses a multiprocessing Pool or concurrent.futures Executor and calls .map/.starmap."""
    has_pool_ctor = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("multiprocessing", "multiprocessing.pool", "concurrent.futures"):
            if any(a.name in _POOL_EXECUTOR_NAMES or a.name == "*" for a in node.names):
                has_pool_ctor = True
        elif isinstance(node, ast.Import):
            if any(a.name in ("multiprocessing", "concurrent.futures") for a in node.names):
                has_pool_ctor = True
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name in _POOL_EXECUTOR_NAMES:
                has_pool_ctor = True
    if not has_pool_ctor:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("map", "starmap"):
                return True
    return False


def stage_tracker_advisory(script: str, stage_name: Optional[str] = None) -> Optional[str]:
    """
    Returns a checkpointing tip when the script runs nested sweep loops (depth >= 2), at least
    three loops, or a monolithic ``pool.map`` / ``starmap`` sweep without incremental per-slice
    checkpointing inside a loop. Returns ``None`` otherwise.
    """
    if not script:
        return None
    try:
        tree = _parse(script)
    except Exception:
        return None
    if _uses_streaming_stage_helper(tree):
        return None
    loops = [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While, ast.AsyncFor))]
    if any(_writes_incrementally(loop) for loop in loops):
        return None

    has_tracker_ref = ("StageTracker" in script) or ("save_checkpoint" in script)
    has_pool_map = _has_monolithic_pool_map(tree)
    has_heavy_loops = (_max_loop_depth(tree) >= 2) or (len(loops) >= 3)

    if not has_heavy_loops and not has_pool_map:
        return None

    slug = stage_name or "<stage_name>"
    if has_tracker_ref:
        return (
            "[Checkpoint advisory] StageTracker is referenced, but `save_stage` / `save_checkpoint` is only called "
            "OUTSIDE your sweep loops (after the entire sweep completes). If the 1800s single-job cap arrives first, "
            "0 slices will be saved. Move `if tracker.is_done(key): continue` and `tracker.save_stage(key, slice_result)` "
            f"INSIDE your outer/middle parameter loop (keep each checkpointed slice <= 60-120s) with `stage_name='{slug}'`."
        )
    if has_pool_map:
        return (
            "[Checkpoint advisory] Monolithic `pool.map` / `starmap` blocks until all tasks finish before writing to disk — "
            "hitting the 1800s cap loses 100% of completed simulations. Partition tasks into batches (~30-120s each) or "
            f"stream via `pool.imap_unordered`, saving each batch inside a loop with `StageTracker('{slug}').save_stage(batch_key, rows)` "
            f"and `stage_name='{slug}'`."
        )
    return (
        "[Checkpoint advisory] This script runs sweep loops but never checkpoints via StageTracker. "
        "If the 1800s job cap or the end of the nightly CI session arrives first, World C only harvests files "
        "already written to the working directory — everything still in memory is lost "
        "(e.g. job_expedition_plastic_dormancy_1797737578_2a5b ran 914s and harvested 0 artifacts). "
        f"Save each unit as it finishes: `from colony_lib.persistence import StageTracker; tracker = StageTracker('{slug}')` "
        "then inside the loop `if tracker.is_done(key): continue` ... `tracker.save_stage(key, result)`, and submit with "
        f"stage_name='{slug}' so a follow-up job can resume via resume_from_job_id."
    )


_DEFAULT_DEFINED_NAMES: Set[str] = set(dir(builtins)) | {
    "__name__", "__file__", "__doc__", "__package__", "__spec__",
    "__cached__", "__builtins__", "__loader__", "__annotations__",
}


def _collect_target_names(target: ast.AST) -> List[Tuple[str, int]]:
    """Extracts (name, lineno) for variables bound by an assignment/for/with target."""
    if isinstance(target, ast.Name):
        return [(target.id, getattr(target, "lineno", 0))]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: List[Tuple[str, int]] = []
        for elt in target.elts:
            out.extend(_collect_target_names(elt))
        return out
    if isinstance(target, ast.Starred):
        return _collect_target_names(target.value)
    return []


def _collect_non_name_target_exprs(target: ast.AST) -> List[ast.AST]:
    """Extracts expressions evaluated on the LHS of an assignment (e.g. obj[idx] or obj.attr)."""
    if isinstance(target, (ast.Tuple, ast.List)):
        out: List[ast.AST] = []
        for elt in target.elts:
            out.extend(_collect_non_name_target_exprs(elt))
        return out
    if isinstance(target, ast.Starred):
        return _collect_non_name_target_exprs(target.value)
    if isinstance(target, ast.Subscript):
        return [target.value, target.slice]
    if isinstance(target, ast.Attribute):
        return [target.value]
    return []


def _collect_top_level_defs(stmts: Iterable[ast.stmt], defs: Dict[str, int]) -> None:
    """First pass: record the earliest line where each name is defined at module scope."""
    def _record(name: str, lineno: int) -> None:
        if not name:
            return
        if name not in defs or (lineno and lineno < defs[name]):
            defs[name] = lineno

    for stmt in stmts:
        lineno = getattr(stmt, "lineno", 0)
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name.split(".", 1)[0]
                _record(bound, lineno)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _record(stmt.name, lineno)
        elif isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                for name, tline in _collect_target_names(t):
                    _record(name, tline)
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                for name, tline in _collect_target_names(stmt.target):
                    _record(name, tline)
        elif isinstance(stmt, ast.AugAssign):
            for name, tline in _collect_target_names(stmt.target):
                _record(name, tline)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            for name, tline in _collect_target_names(stmt.target):
                _record(name, tline)
            _collect_top_level_defs(stmt.body, defs)
            _collect_top_level_defs(stmt.orelse, defs)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                if item.optional_vars is not None:
                    for name, tline in _collect_target_names(item.optional_vars):
                        _record(name, tline)
            _collect_top_level_defs(stmt.body, defs)
        elif isinstance(stmt, (ast.If, ast.While)):
            _collect_top_level_defs(stmt.body, defs)
            _collect_top_level_defs(stmt.orelse, defs)
        elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
            _collect_top_level_defs(stmt.body, defs)
            for handler in stmt.handlers:
                if handler.name:
                    _record(handler.name, getattr(handler, "lineno", lineno))
                _collect_top_level_defs(handler.body, defs)
            _collect_top_level_defs(stmt.orelse, defs)
            _collect_top_level_defs(stmt.finalbody, defs)


def _iter_eager_loads(expr: Optional[ast.AST], local_bound: Set[str]) -> Iterable[Tuple[str, int]]:
    """Yields (name, lineno) for eager Name(ctx=Load) reads in an expression."""
    if expr is None:
        return
    if isinstance(expr, ast.Name):
        if isinstance(expr.ctx, ast.Load) and expr.id not in local_bound:
            yield (expr.id, getattr(expr, "lineno", 0))
        return
    if isinstance(expr, ast.Lambda):
        for d in expr.args.defaults:
            yield from _iter_eager_loads(d, local_bound)
        for d in expr.args.kw_defaults:
            if d is not None:
                yield from _iter_eager_loads(d, local_bound)
        return
    if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        comp_bound = set(local_bound)
        for gen in expr.generators:
            yield from _iter_eager_loads(gen.iter, comp_bound)
            for tname, _ in _collect_target_names(gen.target):
                comp_bound.add(tname)
            for if_expr in gen.ifs:
                yield from _iter_eager_loads(if_expr, comp_bound)
        if isinstance(expr, ast.DictComp):
            yield from _iter_eager_loads(expr.key, comp_bound)
            yield from _iter_eager_loads(expr.value, comp_bound)
        else:
            yield from _iter_eager_loads(expr.elt, comp_bound)
        return
    if isinstance(expr, ast.NamedExpr):
        yield from _iter_eager_loads(expr.value, local_bound)
        if isinstance(expr.target, ast.Name):
            local_bound.add(expr.target.id)
        return
    for child in ast.iter_child_nodes(expr):
        yield from _iter_eager_loads(child, local_bound)


def _is_dead_if_test(test: ast.AST) -> bool:
    if isinstance(test, ast.Constant) and test.value is False:
        return True
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def _has_dynamic_top_level_scope(body: Iterable[ast.stmt]) -> bool:
    """Returns True if top-level statements use star-imports or exec/globals calls."""
    for stmt in body:
        if isinstance(stmt, ast.ImportFrom) and any(a.name == "*" for a in stmt.names):
            return True
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
                if child.func.id in ("exec", "globals"):
                    return True
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name):
            if stmt.value.func.id in ("exec", "globals"):
                return True
        if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            if _has_dynamic_top_level_scope(stmt.body):
                return True
            if _has_dynamic_top_level_scope(getattr(stmt, "orelse", [])):
                return True
        elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
            if _has_dynamic_top_level_scope(stmt.body) or _has_dynamic_top_level_scope(stmt.orelse) or _has_dynamic_top_level_scope(stmt.finalbody):
                return True
            for handler in stmt.handlers:
                if _has_dynamic_top_level_scope(handler.body):
                    return True
    return False


def find_top_level_use_before_def(script: str) -> List[Tuple[int, str, int]]:
    """
    Detects module-level references to names that are only defined later at module scope.

    Returns sorted unique ``(use_lineno, name, first_def_lineno)`` tuples. Bails out safely
    (returns ``[]``) on syntax errors, star-imports, or top-level ``exec`` / ``globals`` calls.
    """
    if not script:
        return []
    try:
        tree = _parse(script)
    except Exception:
        return []
    if not isinstance(tree, ast.Module):
        return []
    if _has_dynamic_top_level_scope(tree.body):
        return []

    all_top_level_defs: Dict[str, int] = {}
    _collect_top_level_defs(tree.body, all_top_level_defs)
    if not all_top_level_defs:
        return []

    future_annotations = any(
        isinstance(s, ast.ImportFrom)
        and s.module == "__future__"
        and any(a.name == "annotations" for a in s.names)
        for s in tree.body
    )

    found: Dict[Tuple[int, str], int] = {}

    def _check_expr(expr: Optional[ast.AST], defined: Set[str]) -> None:
        if expr is None:
            return
        local_bound = set(defined)
        for name, lineno in _iter_eager_loads(expr, local_bound):
            if name in defined:
                continue
            def_line = all_top_level_defs.get(name)
            if def_line is not None and def_line > lineno:
                key = (lineno, name)
                if key not in found:
                    found[key] = def_line

    def _check_annotations_and_defaults(args: ast.arguments, returns: Optional[ast.AST], defined: Set[str]) -> None:
        for d in args.defaults:
            _check_expr(d, defined)
        for d in args.kw_defaults:
            _check_expr(d, defined)
        if not future_annotations:
            all_args = list(getattr(args, "posonlyargs", [])) + list(args.args) + list(args.kwonlyargs)
            if args.vararg is not None:
                all_args.append(args.vararg)
            if args.kwarg is not None:
                all_args.append(args.kwarg)
            for a in all_args:
                _check_expr(a.annotation, defined)
            _check_expr(returns, defined)

    def _walk_stmts(stmts: Iterable[ast.stmt], defined: Set[str]) -> Set[str]:
        cur = set(defined)
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    if alias.name != "*":
                        cur.add(alias.asname or alias.name.split(".", 1)[0])
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in stmt.decorator_list:
                    _check_expr(dec, cur)
                _check_annotations_and_defaults(stmt.args, stmt.returns, cur)
                cur.add(stmt.name)
            elif isinstance(stmt, ast.ClassDef):
                for dec in stmt.decorator_list:
                    _check_expr(dec, cur)
                for base in stmt.bases:
                    _check_expr(base, cur)
                for kw in stmt.keywords:
                    _check_expr(kw.value, cur)
                cur.add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                _check_expr(stmt.value, cur)
                for t in stmt.targets:
                    for lhs_expr in _collect_non_name_target_exprs(t):
                        _check_expr(lhs_expr, cur)
                for t in stmt.targets:
                    for name, _ in _collect_target_names(t):
                        cur.add(name)
            elif isinstance(stmt, ast.AnnAssign):
                if not future_annotations:
                    _check_expr(stmt.annotation, cur)
                _check_expr(stmt.value, cur)
                for lhs_expr in _collect_non_name_target_exprs(stmt.target):
                    _check_expr(lhs_expr, cur)
                if stmt.value is not None:
                    for name, _ in _collect_target_names(stmt.target):
                        cur.add(name)
            elif isinstance(stmt, ast.AugAssign):
                _check_expr(stmt.target, cur)
                _check_expr(stmt.value, cur)
                for name, _ in _collect_target_names(stmt.target):
                    cur.add(name)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _check_expr(stmt.iter, cur)
                body_def = set(cur)
                for name, _ in _collect_target_names(stmt.target):
                    body_def.add(name)
                body_out = _walk_stmts(stmt.body, body_def)
                else_out = _walk_stmts(stmt.orelse, cur)
                cur |= body_out | else_out
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                with_def = set(cur)
                for item in stmt.items:
                    _check_expr(item.context_expr, with_def)
                    if item.optional_vars is not None:
                        for name, _ in _collect_target_names(item.optional_vars):
                            with_def.add(name)
                body_out = _walk_stmts(stmt.body, with_def)
                cur |= body_out
            elif isinstance(stmt, ast.If):
                _check_expr(stmt.test, cur)
                if _is_dead_if_test(stmt.test):
                    else_out = _walk_stmts(stmt.orelse, cur)
                    cur |= else_out
                else:
                    body_out = _walk_stmts(stmt.body, cur)
                    else_out = _walk_stmts(stmt.orelse, cur)
                    cur |= body_out | else_out
            elif isinstance(stmt, ast.While):
                _check_expr(stmt.test, cur)
                body_out = _walk_stmts(stmt.body, cur)
                else_out = _walk_stmts(stmt.orelse, cur)
                cur |= body_out | else_out
            elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
                body_out = _walk_stmts(stmt.body, cur)
                merged = set(cur) | body_out
                for handler in stmt.handlers:
                    if handler.type is not None:
                        _check_expr(handler.type, merged)
                    h_def = set(merged)
                    if handler.name:
                        h_def.add(handler.name)
                    merged |= _walk_stmts(handler.body, h_def)
                merged |= _walk_stmts(stmt.orelse, body_out)
                merged |= _walk_stmts(stmt.finalbody, merged)
                cur = merged
            elif isinstance(stmt, ast.Expr):
                _check_expr(stmt.value, cur)
            elif isinstance(stmt, ast.Assert):
                _check_expr(stmt.test, cur)
                _check_expr(stmt.msg, cur)
            elif isinstance(stmt, ast.Raise):
                _check_expr(stmt.exc, cur)
                _check_expr(stmt.cause, cur)
            elif isinstance(stmt, ast.Delete):
                for t in stmt.targets:
                    for lhs_expr in _collect_non_name_target_exprs(t):
                        _check_expr(lhs_expr, cur)
            elif isinstance(stmt, ast.Return):
                _check_expr(stmt.value, cur)
        return cur

    _walk_stmts(tree.body, _DEFAULT_DEFINED_NAMES)
    return sorted((lineno, name, def_line) for (lineno, name), def_line in found.items())


def format_top_level_use_before_def(issues: Iterable[Tuple[int, str, int]]) -> str:
    return "\n".join(
        f"- line {use_line}: '{name}' is referenced at module scope before it is defined at line {def_line} "
        "(would raise NameError at runtime; py_compile does not catch this)."
        for use_line, name, def_line in issues
    )


__all__ = [
    "CHECKED_MODULES",
    "KNOWN_HINTS",
    "find_unresolved_attributes",
    "format_unresolved_attributes",
    "find_top_level_use_before_def",
    "format_top_level_use_before_def",
    "stage_tracker_advisory",
]
