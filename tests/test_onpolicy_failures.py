import json

from model_forge.onpolicy_failures import DEFAULT_DIR, load_onpolicy_failure_pairs


def test_invariant_mind_2026_12_20_pairs_are_loaded_and_well_formed():
    pairs = load_onpolicy_failure_pairs(lineage="invariant_mind")
    tags = {p["metadata"]["tag"] for p in pairs}
    assert {
        "onpolicy_edit_file_after_explicit_refusal",
        "onpolicy_degenerate_polyfit_fix",
        "onpolicy_shrink_design_on_timeout",
    } <= tags
    for p in pairs:
        assert p["chosen"] != p["rejected"]
        for side in ("chosen", "rejected"):
            body = p[side]
            assert body.startswith("<think>") and "</think>" in body and "<tool_call>" in body
            call = json.loads(body.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0])
            assert call["name"] and isinstance(call["arguments"], dict)
    degenerate = next(p for p in pairs if p["metadata"]["tag"] == "onpolicy_degenerate_polyfit_fix")
    assert "np.log([N] * M)" in degenerate["rejected"]
    assert "seed=1000 * n + m" in degenerate["chosen"]


def test_repeat_upweights_with_distinct_prompts_and_skips_invalid_rows(tmp_path):
    good = {"prompt": "p", "chosen": "<think>\na\n</think>\n\nA", "rejected": "<think>\nb\n</think>\n\nB", "metadata": {"lineage": "x"}}
    same = {"prompt": "p2", "chosen": "S", "rejected": "S"}
    missing = {"prompt": "p3", "chosen": "C"}
    (tmp_path / "f.jsonl").write_text("\n".join(json.dumps(r) for r in (good, same, missing)) + "\nnot json\n", encoding="utf-8")
    rows = load_onpolicy_failure_pairs(tmp_path, repeat=3)
    assert len(rows) == 3
    assert len({r["prompt"] for r in rows}) == 3
    assert all(r["metadata"]["source_file"] == "f.jsonl" for r in rows)
    assert load_onpolicy_failure_pairs(tmp_path / "missing_dir") == []


def test_default_dir_points_at_repo_data():
    assert DEFAULT_DIR.name == "onpolicy_failures" and DEFAULT_DIR.parent.name == "data"
