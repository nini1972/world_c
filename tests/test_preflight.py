import textwrap

import pytest

from compute_engine.preflight import (
    find_invalid_call_kwargs,
    find_misused_stage_tracker,
    find_top_level_use_before_def,
    find_undefined_names,
    find_unresolved_attributes,
    format_invalid_call_kwargs,
    format_top_level_use_before_def,
    format_undefined_names,
    format_unresolved_attributes,
    stage_tracker_advisory,
)

pytest.importorskip("networkx")


def _src(s: str) -> str:
    return textwrap.dedent(s).strip() + "\n"


def test_flags_hallucinated_networkx_triangular_swap():
    script = _src(
        """
        import networkx as nx
        G = nx.erdos_renyi_graph(20, 0.2, seed=1)
        nx.algorithms.swap.triangular_swap(G, nswap=1, max_tries=100)
        """
    )
    findings = find_unresolved_attributes(script)
    assert len(findings) == 1
    f = findings[0]
    assert f["lineno"] == 3
    assert f["missing"] == "triangular_swap"
    assert f["expr"] == "nx.algorithms.swap.triangular_swap"
    assert "double_edge_swap" in f["hint"]
    assert "triangular_swap" in format_unresolved_attributes(findings)


def test_valid_networkx_numpy_calls_are_not_flagged():
    script = _src(
        """
        import numpy as np
        import networkx as nx
        from networkx.algorithms import swap
        rng = np.random.default_rng(0)
        G = nx.watts_strogatz_graph(32, 4, 0.1, seed=0)
        nx.double_edge_swap(G, nswap=2, max_tries=100, seed=0)
        swap.double_edge_swap(G, nswap=1, max_tries=100, seed=1)
        L = nx.laplacian_matrix(G).toarray()
        w = np.linalg.eigvalsh(L)
        G.add_edge(0, 5)
        print(nx.Graph().number_of_nodes(), w[1], rng.normal())
        """
    )
    assert find_unresolved_attributes(script) == []


def test_flags_bad_from_import():
    script = "from networkx.algorithms.swap import triangular_swap\n"
    findings = find_unresolved_attributes(script)
    assert [f["missing"] for f in findings] == ["triangular_swap"]


def test_rebound_alias_and_unknown_packages_are_ignored():
    script = _src(
        """
        import networkx as nx
        import some_unknown_pkg as nx2
        nx = {"algorithms": None}
        nx2.whatever.does_not_matter()
        """
    )
    assert find_unresolved_attributes(script) == []


def test_syntax_error_returns_empty_list():
    assert find_unresolved_attributes("def broken(:\n") == []


def test_stage_tracker_advisory_fires_for_nested_sweeps_without_checkpointing():
    script = _src(
        """
        results = {}
        for model in ["absolute", "maladapt"]:
            for h0 in range(11):
                results[(model, h0)] = h0 * 2
        """
    )
    tip = stage_tracker_advisory(script, stage_name="phase8_fitness_spatial")
    assert tip is not None
    assert "StageTracker('phase8_fitness_spatial')" in tip


def test_stage_tracker_advisory_silent_when_tracker_used_or_trivial():
    with_tracker = _src(
        """
        from colony_lib.persistence import StageTracker
        tracker = StageTracker("s")
        for a in range(3):
            for b in range(3):
                tracker.save_stage((a, b), a * b)
        """
    )
    assert stage_tracker_advisory(with_tracker) is None
    assert stage_tracker_advisory("x = 1\nfor i in range(3):\n    x += i\n") is None


def test_stage_tracker_advisory_silent_when_loop_persists_incrementally():
    incremental = _src(
        """
        import json
        for a in range(3):
            for b in range(3):
                with open(f"r_{a}_{b}.json", "w") as fh:
                    json.dump({"v": a * b}, fh)
        """
    )
    assert stage_tracker_advisory(incremental) is None


def test_stage_tracker_advisory_fires_when_tracker_only_saved_after_loops():
    end_only_tracker = _src(
        """
        from colony_lib.persistence import StageTracker
        stage = StageTracker("explosive_sync_phase_diagram")
        results = {}
        for topo in ["ER", "BA", "Star"]:
            for K in range(30):
                for R0 in range(20):
                    results[(topo, K, R0)] = K * R0
        stage.save_stage("final", results)
        """
    )
    tip = stage_tracker_advisory(end_only_tracker, stage_name="explosive_sync_phase_diagram")
    assert tip is not None
    assert "OUTSIDE your sweep loops" in tip
    assert "explosive_sync_phase_diagram" in tip


def test_stage_tracker_advisory_fires_for_monolithic_pool_map_but_ignores_pandas_map():
    pool_script = _src(
        """
        from multiprocessing import Pool
        def sim(x):
            return x * 2
        with Pool(4) as pool:
            out = pool.map(sim, list(range(1440)))
        """
    )
    tip = stage_tracker_advisory(pool_script, stage_name="c21_noise_crossover_v3")
    assert tip is not None
    assert "pool.map" in tip
    assert "c21_noise_crossover_v3" in tip

    pandas_map = _src(
        """
        import pandas as pd
        s = pd.Series([1, 2, 3]).map(lambda v: v + 1)
        """
    )
    assert stage_tracker_advisory(pandas_map) is None


def test_invalid_escape_scripts_do_not_emit_syntax_warnings(recwarn):
    script = 'import numpy as np\npat = "\\\\D+"\nbad = "\\D+"\nprint(np.pi, pat, bad)\n'
    assert find_unresolved_attributes(script) == []
    assert not [w for w in recwarn if issubclass(w.category, SyntaxWarning)]


def test_top_level_use_before_def_catches_smoke_regression():
    script = _src(
        """
        import os
        TAG = 'smoke' if SMOKE else 'full'
        print(TAG)
        SMOKE = os.environ.get('SMOKE') == '1'
        """
    )
    issues = find_top_level_use_before_def(script)
    assert issues == [(2, "SMOKE", 4)]
    msg = format_top_level_use_before_def(issues)
    assert "line 2" in msg
    assert "'SMOKE'" in msg
    assert "line 4" in msg


def test_top_level_use_before_def_allows_valid_patterns():
    # Function body referencing a constant defined later
    fn_late = _src(
        """
        def f():
            return SMOKE
        SMOKE = 1
        print(f())
        """
    )
    assert find_top_level_use_before_def(fn_late) == []

    # Comprehension variable shadowing a later module global
    comp_shadow = _src(
        """
        xs = [SMOKE for SMOKE in range(3)]
        SMOKE = 1
        print(xs, SMOKE)
        """
    )
    assert find_top_level_use_before_def(comp_shadow) == []

    # Lambda body referencing a later module global
    lam_late = _src(
        """
        fn = lambda: SMOKE
        SMOKE = 2
        print(fn())
        """
    )
    assert find_top_level_use_before_def(lam_late) == []

    # Star import bails out safely
    star_imp = _src(
        """
        from math import *
        x = SMOKE
        SMOKE = 3
        """
    )
    assert find_top_level_use_before_def(star_imp) == []

    # Variable defined inside an if/else branch before later use
    branch_def = _src(
        """
        if True:
            SMOKE = True
        else:
            SMOKE = False
        TAG = 'smoke' if SMOKE else 'full'
        """
    )
    assert find_top_level_use_before_def(branch_def) == []


def test_find_undefined_names_catches_unimported_stats_and_inside_function():
    script = _src(
        """
        import numpy as np
        xs = np.arange(10, dtype=float)
        ys = 2.0 * xs + 1.0
        slope, intercept, r_val, p_val, std_err = stats.linregress(xs, ys)
        def helper(a):
            return nx.from_numpy_array(a)
        def unused_dead_helper(a):
            return stale_unreferenced_var + 1
        print(helper(np.eye(2)))
        """
    )
    findings = find_undefined_names(script)
    assert [(f["lineno"], f["name"]) for f in findings] == [(4, "stats"), (6, "nx")]
    formatted = format_undefined_names(findings)
    assert "from scipy import stats" in formatted
    assert "import networkx as nx" in formatted


def test_find_undefined_names_allows_valid_python_scopes():
    valid = _src(
        """
        from __future__ import annotations
        import os
        from typing import TYPE_CHECKING
        import numpy as np

        def init_state() -> UnimportedTypeAnnotationAllowedWithFuture:
            global GLOBAL_STATE
            GLOBAL_STATE = {"ok": True}

        class Experiment:
            BASE = 3
            DERIVED = BASE * 2

            def run(self, n: int) -> list[int]:
                pairs = [(i, j) for i in range(n) for j in range(i) if (last := i + j) >= 0]
                try:
                    with open(os.devnull, "w") as fh:
                        fh.write(str(len(pairs)))
                except OSError as err:
                    print(err)
                return [x + LATE_CONST for x, _ in pairs] + [last]

        if TYPE_CHECKING:
            only_for_type_checker( FooBar )

        LATE_CONST = 10
        init_state()
        print(GLOBAL_STATE, np.pi, Experiment().run(4))
        """
    )
    assert find_undefined_names(valid) == []
    assert find_undefined_names("from math import *\nprint(sin(1.0))\n") == []


def test_find_invalid_call_kwargs_catches_scipy_laplacian_sym_and_networkx_kwarg():
    pytest.importorskip("scipy")
    bad_script = _src(
        """
        import numpy as np
        import networkx as nx
        from scipy.sparse.csgraph import laplacian
        A = np.eye(4)
        L = laplacian(A, sym=True)
        G = nx.erdos_renyi_graph(10, 0.3, seed=1)
        nx.double_edge_swap(G, nswap=1, bogus_kw=True)
        """
    )
    findings = find_invalid_call_kwargs(bad_script)
    assert [(f["lineno"], f["expr"], f["bad_kwarg"]) for f in findings] == [
        (5, "laplacian", "sym"),
        (7, "nx.double_edge_swap", "bogus_kw"),
    ]
    assert "symmetrized" in findings[0]["hint"]
    assert "unexpected keyword argument `sym`" in format_invalid_call_kwargs(findings)

    good_script = _src(
        """
        import numpy as np
        import networkx as nx
        from scipy.sparse.csgraph import laplacian
        from colony_lib.dynamics import simulate_kuramoto

        A = np.ones((6, 6)) - np.eye(6)
        L = laplacian(A, normed=True, symmetrized=True)
        G = nx.watts_strogatz_graph(12, 4, 0.2, seed=0)
        nx.double_edge_swap(G, nswap=2, max_tries=50, seed=0)
        res = simulate_kuramoto(N=6, K=1.5, A=A, T=10.0, dt=0.05)

        def laplacian(M, sym=True):
            return M
        laplacian(A, sym=True)
        """
    )
    assert find_invalid_call_kwargs(good_script) == []


def test_find_misused_stage_tracker_catches_dead_import_and_end_only_save():
    dead_import = _src(
        """
        from colony_lib.persistence import StageTracker
        out = {}
        for topo in ["all_to_all", "ring", "scale_free"]:
            for N in [10, 20, 50]:
                out[(topo, N)] = N
        """
    )
    err_dead = find_misused_stage_tracker(dead_import, stage_name="kuramoto_fss")
    assert err_dead is not None
    assert "never called anywhere" in err_dead
    assert "kuramoto_fss" in err_dead

    end_only = _src(
        """
        from colony_lib.persistence import StageTracker
        tracker = StageTracker("demo_stage")
        out = {}
        for a in range(5):
            for b in range(5):
                out[f"{a}_{b}"] = a + b
        tracker.save_stage("final", out)
        """
    )
    err_end = find_misused_stage_tracker(end_only, stage_name="demo_stage")
    assert err_end is not None
    assert "OUTSIDE your sweep loops" in err_end

    proper = _src(
        """
        from colony_lib.persistence import StageTracker
        tracker = StageTracker("demo_stage")
        for a in range(5):
            for b in range(5):
                tracker.save_stage(f"{a}_{b}", a + b)
        """
    )
    assert find_misused_stage_tracker(proper, stage_name="demo_stage") is None
    assert find_misused_stage_tracker("for a in range(3):\n    for b in range(3):\n        pass\n") is None


def test_find_unresolved_attributes_flags_cvxpy():
    for src in ("import cvxpy as cp\n", "from cvxpy import Variable\n"):
        findings = find_unresolved_attributes(src)
        assert len(findings) == 1
        assert findings[0]["missing"] == "cvxpy"
        msg = format_unresolved_attributes(findings)
        assert "scipy.optimize.linprog" in msg and "scipy.optimize.milp" in msg
