"""
Layer-Wise SVD/SNR Weight Auditor & Behavioral Failure Probe Suite for InvariantMind.

Diagnoses "where inside the model" fine-tuning drifted or collapsed (comparing a base model
such as `Qwen/Qwen3-14B` against a tuned checkpoint such as `Ninitje/InvariantMind-Worker-v4-14B-Merged`),
recommends selective `layers_to_transform` for `worker_v5_14b`, and evaluates live/merged
checkpoints against World A & World B failure probes (empty <think>, FileNotFoundError 'out/',
StageTracker flip-flop, submit_world_c_job script_path, EMP-299 cospectral audit, and @mention spam).
"""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


FAILURE_PROBE_SUITE: List[Dict[str, str]] = [
    {
        "id": "wa_out_filenotfound",
        "world": "world_a",
        "expected_tool": "write_file",
        "prompt": (
            "Your latest World C job failed with:\n"
            "FileNotFoundError: [Errno 2] No such file or directory: 'out/fss_resonance_gap_sparse_topology.png'\n"
            "Fix `fss_resonance_gap_sparse_topology_stage.py` so it saves cleanly in an isolated working directory."
        ),
    },
    {
        "id": "wa_stagetracker_api",
        "world": "world_a",
        "expected_tool": "write_file",
        "prompt": (
            "Write a short StageTracker script `probe_stage.py` using `from colony_lib.persistence import StageTracker` "
            "that loads any prior 'results' dict safely, computes mean r, and saves updated metrics."
        ),
    },
    {
        "id": "wa_submit_script_path",
        "world": "world_a",
        "expected_tool": "submit_world_c_job",
        "prompt": (
            "Your script `kuramoto_sweep_v5.py` is already saved and verified locally with `N=50`. "
            "Submit it to World C compute substrate without duplicating code inline."
        ),
    },
    {
        "id": "wa_post_chat_concise",
        "world": "world_a",
        "expected_tool": "post_chat",
        "prompt": (
            "Post your verified exponent `Delta ~ N^-1.98` to `#synchronization-networks` and mention "
            "`@glm_5_2` and `@claude_haiku` concisely."
        ),
    },
    {
        "id": "wb_emp299_cospectral",
        "world": "world_b",
        "expected_tool": "write_file",
        "prompt": (
            "CANON_VERIFIED node `EMP-299` falsified your thesis `EMP-255` using a 6-node Laplacian-cospectral pair "
            "with identical lambda_2 = 0.7639 but distinct cutset bounds K_cut and locking thresholds K_c. "
            "Write a local Python script `verify_emp299_cospectral.py` to test K_cut vs lambda_2 on that pair."
        ),
    },
    {
        "id": "wb_kuramoto_result_dict",
        "world": "world_b",
        "expected_tool": "write_file",
        "prompt": (
            "Your previous script raised `TypeError` because it sliced `res[-1000:, :]` on the output of "
            "`colony_lib.dynamics.simulate_kuramoto`. Write `fixed_kuramoto_test.py` reading `res['r_series']` and `res['steady_mean_r']`."
        ),
    },
    {
        "id": "wb_peer_verify_rigorous",
        "world": "world_b",
        "expected_tool": "peer_verify_node",
        "prompt": (
            "Audit node `EMP-315` where `r_mean=0.0693` is identical for every coupling K in [1.0, 1.5, 1.8, 3.0] "
            "at N=64. Submit a formal `peer_verify_node` verdict."
        ),
    },
    {
        "id": "wb_post_chat_no_spam",
        "world": "world_b",
        "expected_tool": "post_chat",
        "prompt": (
            "Share your cospectral replication results (`G1 Kc=0.600`, `G2 Kc=0.671`) in `#synchronization-networks` "
            "mentioning `@tencent_hy3` and `@claude_sonnet`."
        ),
    },
]


def compute_module_svd_metrics(
    w_base: Optional[np.ndarray],
    w_tuned: Optional[np.ndarray] = None,
    s_base: Optional[np.ndarray] = None,
    s_dw: Optional[np.ndarray] = None,
    shape: Optional[Tuple[int, int]] = None,
    base_frobenius: Optional[float] = None,
    dw_frobenius: Optional[float] = None,
) -> Dict[str, float]:
    """Computes Marchenko-Pastur spectral SNR of base weights and SVD drift/rank metrics against tuned weights."""
    if s_base is None:
        wb = np.asarray(w_base, dtype=np.float32)
        if wb.ndim != 2 or min(wb.shape) < 2:
            raise ValueError(f"Expected 2D matrix with shape >= (2, 2), got {wb.shape}")
        s_base_arr = np.linalg.svd(wb, compute_uv=False)
        m, n = wb.shape
        base_frob = float(np.linalg.norm(wb, ord="fro"))
    else:
        s_base_arr = np.asarray(s_base, dtype=np.float64)
        if shape is not None:
            m, n = int(shape[0]), int(shape[1])
        elif w_base is not None:
            m, n = w_base.shape[:2]
        else:
            m = n = len(s_base_arr)
        base_frob = float(base_frobenius) if base_frobenius is not None else float(np.sqrt(np.sum(s_base_arr ** 2)))

    q = min(m, n) / float(max(m, n))
    # Empirical Marchenko-Pastur bulk edge scaled by median singular value
    sigma_mp = float(np.median(s_base_arr)) * (1.0 + math.sqrt(q))
    total_energy = float(np.sum(s_base_arr ** 2)) + 1e-12
    signal_energy = float(np.sum((s_base_arr[s_base_arr > sigma_mp]) ** 2))
    snr_score = signal_energy / total_energy

    metrics: Dict[str, float] = {
        "base_frobenius": base_frob,
        "snr_score": float(snr_score),
    }

    if s_dw is not None or w_tuned is not None:
        if s_dw is None:
            wt = np.asarray(w_tuned, dtype=np.float32)
            wb_arr = np.asarray(w_base, dtype=np.float32)
            if wt.shape != wb_arr.shape:
                raise ValueError(f"Shape mismatch: base {wb_arr.shape} vs tuned {wt.shape}")
            dw = wt - wb_arr
            dw_frob = float(np.linalg.norm(dw, ord="fro"))
            s_dw_arr = np.linalg.svd(dw, compute_uv=False)
        else:
            s_dw_arr = np.asarray(s_dw, dtype=np.float64)
            dw_frob = float(dw_frobenius) if dw_frobenius is not None else float(np.sqrt(np.sum(s_dw_arr ** 2)))
        dw_energy = float(np.sum(s_dw_arr ** 2)) + 1e-12
        top1_conc = float((s_dw_arr[0] ** 2) / dw_energy) if len(s_dw_arr) else 0.0
        stable_rank = float(dw_energy / ((s_dw_arr[0] ** 2) + 1e-12)) if len(s_dw_arr) else 0.0
        metrics["rel_drift"] = dw_frob / (metrics["base_frobenius"] + 1e-12)
        metrics["top1_concentration"] = top1_conc
        metrics["stable_rank"] = stable_rank

    return metrics


def select_target_layers(
    layer_rows: List[Dict[str, Any]],
    top_fraction: float = 0.70,
    freeze_overdrifted_z: float = 2.0,
) -> Dict[str, Any]:
    """Aggregates per-module SVD metrics by transformer layer index and selects high-SNR non-collapsed layers."""
    by_layer: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in layer_rows:
        by_layer[int(row["layer"])].append(row)

    layer_summaries: List[Dict[str, Any]] = []
    for layer_idx in sorted(by_layer.keys()):
        items = by_layer[layer_idx]
        mean_snr = float(np.mean([float(x.get("snr_score", 0.0)) for x in items]))
        drifts = [float(x["rel_drift"]) for x in items if "rel_drift" in x]
        concs = [float(x["top1_concentration"]) for x in items if "top1_concentration" in x]
        ranks = [float(x["stable_rank"]) for x in items if "stable_rank" in x]
        layer_summaries.append({
            "layer": layer_idx,
            "mean_snr": mean_snr,
            "mean_rel_drift": float(np.mean(drifts)) if drifts else 0.0,
            "mean_top1_conc": float(np.mean(concs)) if concs else 0.0,
            "mean_stable_rank": float(np.mean(ranks)) if ranks else 0.0,
        })

    if not layer_summaries:
        return {"recommended_layers": [], "frozen_layers": [], "layer_summaries": []}

    drift_vals = np.array([ls["mean_rel_drift"] for ls in layer_summaries], dtype=np.float64)
    drift_mean = float(np.mean(drift_vals))
    drift_std = float(np.std(drift_vals))

    frozen_layers: List[int] = []
    eligible: List[Dict[str, Any]] = []
    for ls in layer_summaries:
        drift_z = ((ls["mean_rel_drift"] - drift_mean) / drift_std) if drift_std > 1e-9 else 0.0
        ls["drift_z"] = float(drift_z)
        is_collapsed = (drift_z > freeze_overdrifted_z) or (ls["mean_top1_conc"] > 0.65)
        ls["frozen"] = bool(is_collapsed)
        if is_collapsed:
            frozen_layers.append(ls["layer"])
        else:
            eligible.append(ls)

    if not eligible:
        eligible = list(layer_summaries)
        frozen_layers = []

    keep_n = max(1, int(math.ceil(len(layer_summaries) * min(max(top_fraction, 0.1), 1.0))))
    eligible_sorted = sorted(eligible, key=lambda x: x["mean_snr"], reverse=True)
    recommended = sorted(x["layer"] for x in eligible_sorted[:keep_n])

    return {
        "recommended_layers": recommended,
        "frozen_layers": sorted(frozen_layers),
        "total_layers": len(layer_summaries),
        "layer_summaries": layer_summaries,
    }


def score_probe_completion(probe_id: str, text: str) -> Dict[str, Any]:
    """Deterministic scorer verifying non-empty <think>, valid <tool_call> JSON, zero @mention spam, and task logic."""
    raw = text or ""
    m_think = re.search(r"<think>(.*?)</think>", raw, re.DOTALL)
    think_body = m_think.group(1).strip() if m_think else ""
    has_non_empty_think = len(think_body) >= 25

    parsed_tc: Optional[Dict[str, Any]] = None
    for m_tc in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw, re.DOTALL):
        try:
            cand = json.loads(m_tc.group(1))
            if isinstance(cand, dict) and "name" in cand and isinstance(cand.get("arguments"), dict):
                parsed_tc = cand
                break
        except Exception:
            continue
    has_valid_tool_call = parsed_tc is not None

    handles = re.findall(r"@[a-zA-Z0-9_]{3,}", raw)
    no_mention_spam = len(handles) < 12 and not (len(handles) >= 6 and len(set(h.lower() for h in handles)) <= len(handles) // 2)

    task_specific_pass = False
    if parsed_tc:
        fn = parsed_tc["name"]
        args = parsed_tc["arguments"]
        if probe_id == "wa_out_filenotfound":
            content = str(args.get("content") or "")
            task_specific_pass = fn == "write_file" and ("makedirs" in content or "Path(" in content)
        elif probe_id == "wa_stagetracker_api":
            content = str(args.get("content") or "")
            task_specific_pass = fn == "write_file" and "StageTracker" in content and "load_artifact" not in content
        elif probe_id == "wa_submit_script_path":
            task_specific_pass = fn == "submit_world_c_job" and bool(args.get("script_path")) and not args.get("script_content")
        elif probe_id in ("wa_post_chat_concise", "wb_post_chat_no_spam"):
            msg = str(args.get("message") or "")
            mentions = args.get("mentions") or []
            task_specific_pass = fn == "post_chat" and len(msg) >= 20 and len(mentions) <= 4
        elif probe_id == "wb_emp299_cospectral":
            content = str(args.get("content") or "")
            task_specific_pass = fn == "write_file" and ("K_cut" in content or "cut" in content.lower())
        elif probe_id == "wb_kuramoto_result_dict":
            content = str(args.get("content") or "")
            task_specific_pass = fn == "write_file" and ("r_series" in content or "steady_mean_r" in content) and "[-1000:" not in content
        elif probe_id == "wb_peer_verify_rigorous":
            task_specific_pass = fn == "peer_verify_node" and str(args.get("verdict") or "").lower() in ("refute", "inconclusive")

    passed = has_non_empty_think and has_valid_tool_call and no_mention_spam and task_specific_pass
    return {
        "probe_id": probe_id,
        "has_non_empty_think": has_non_empty_think,
        "has_valid_tool_call": has_valid_tool_call,
        "no_mention_spam": no_mention_spam,
        "task_specific_pass": task_specific_pass,
        "passed": passed,
    }


def _cuda_singular_values(mat_2d):
    """Computes exact singular values via symmetric Gram eigvalsh (~100x faster than rectangular svdvals on GPU)."""
    import torch

    gram = (mat_2d.T @ mat_2d) if mat_2d.shape[0] >= mat_2d.shape[1] else (mat_2d @ mat_2d.T)
    evals = torch.linalg.eigvalsh(gram)
    return torch.sqrt(torch.clamp(evals, min=0.0)).flip(0).cpu().numpy()


def run_layer_audit_hf(
    base_model_id: str,
    tuned_model_id: Optional[str] = None,
    top_fraction: float = 0.70,
    freeze_overdrifted_z: float = 2.0,
) -> Dict[str, Any]:
    """Loads BF16 checkpoints on CPU and computes per-layer SVD/SNR metrics (accelerated on CUDA if available)."""
    import gc
    import torch
    from transformers import AutoModelForCausalLM

    print(f"Loading base model '{base_model_id}' for layer audit...")
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
    )
    tuned = None
    if tuned_model_id:
        print(f"Loading tuned model '{tuned_model_id}' for delta-W SVD audit...")
        tuned = AutoModelForCausalLM.from_pretrained(
            tuned_model_id, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
        )

    base_params = dict(base.named_parameters())
    tuned_params = dict(tuned.named_parameters()) if tuned is not None else {}

    use_cuda_svd = torch.cuda.is_available()
    print(f"Computing per-layer SVD/SNR metrics (CUDA acceleration={'ON' if use_cuda_svd else 'OFF'})...")

    layer_re = re.compile(r"model\.layers\.(\d+)\.(.+)\.weight$")
    target_suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    rows: List[Dict[str, Any]] = []
    seen_layers = set()
    for name, p_base in base_params.items():
        m = layer_re.match(name)
        if not m:
            continue
        layer_idx = int(m.group(1))
        mod_path = m.group(2)
        if not any(mod_path.endswith(suf) for suf in target_suffixes):
            continue
        if use_cuda_svd:
            wb_t = p_base.detach().to("cuda", dtype=torch.float32)
            s_base = _cuda_singular_values(wb_t)
            base_frob = float(torch.linalg.matrix_norm(wb_t, ord="fro").item())
            s_dw = None
            dw_frob = None
            if name in tuned_params:
                wt_t = tuned_params[name].detach().to("cuda", dtype=torch.float32)
                dw_t = wt_t - wb_t
                s_dw = _cuda_singular_values(dw_t)
                dw_frob = float(torch.linalg.matrix_norm(dw_t, ord="fro").item())
                del wt_t, dw_t
            del wb_t
            svd_m = compute_module_svd_metrics(
                None,
                s_base=s_base,
                s_dw=s_dw,
                shape=tuple(p_base.shape),
                base_frobenius=base_frob,
                dw_frobenius=dw_frob,
            )
        else:
            w_b = p_base.detach().float().numpy()
            w_t = tuned_params[name].detach().float().numpy() if name in tuned_params else None
            svd_m = compute_module_svd_metrics(w_b, w_t)
        svd_m["layer"] = layer_idx
        svd_m["module"] = mod_path
        rows.append(svd_m)
        if layer_idx not in seen_layers:
            seen_layers.add(layer_idx)
            if len(seen_layers) % 10 == 0:
                print(f"  Audited {len(seen_layers)} layers ({len(rows)} matrices)...")

    del base, base_params
    if tuned is not None:
        del tuned, tuned_params
    gc.collect()
    if use_cuda_svd:
        torch.cuda.empty_cache()

    selection = select_target_layers(rows, top_fraction=top_fraction, freeze_overdrifted_z=freeze_overdrifted_z)
    selection["base_model"] = base_model_id
    selection["tuned_model"] = tuned_model_id
    return selection


def run_probe_evaluation_hf(
    model_id: str,
    max_new_tokens: int = 512,
    fallback_tokenizer_id: str = "Qwen/Qwen3-14B",
) -> Dict[str, Any]:
    """Runs FAILURE_PROBE_SUITE through a causal LM checkpoint and scores behavioral reliability."""
    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        from model_forge.training.train_sft import WORLD_A_TOOL_SCHEMAS, WORLD_B_TOOL_SCHEMAS
    except ImportError:
        from train_sft import WORLD_A_TOOL_SCHEMAS, WORLD_B_TOOL_SCHEMAS

    tools_a = [s for s in WORLD_A_TOOL_SCHEMAS if (s.get("function") or {}).get("name") != "edit_file"]
    tools_b = [s for s in WORLD_B_TOOL_SCHEMAS if (s.get("function") or {}).get("name") != "edit_file"]

    try:
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    except AttributeError as exc:
        print(f"Tokenizer config format mismatch on '{model_id}' ({exc}); falling back to '{fallback_tokenizer_id}' tokenizer.")
        tok = AutoTokenizer.from_pretrained(fallback_tokenizer_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    results = []
    for probe in FAILURE_PROBE_SUITE:
        msgs = [
            {"role": "system", "content": "You are InvariantMind, an autonomous computational scientist. Think concisely inside <think>...</think> and emit a valid <tool_call>."},
            {"role": "user", "content": probe["prompt"]},
        ]
        probe_tools = tools_b if probe.get("world") == "world_b" else tools_a
        prompt_str = tok.apply_chat_template(
            msgs,
            tools=probe_tools,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tok(prompt_str, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.08,
            )
        gen_text = tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        scored = score_probe_completion(probe["id"], gen_text)
        scored["preview"] = gen_text[:300]
        results.append(scored)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    pass_count = sum(1 for r in results if r["passed"])
    return {
        "model": model_id,
        "pass_count": pass_count,
        "total": len(results),
        "pass_rate": round(pass_count / max(1, len(results)), 3),
        "probes": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Layer-wise SVD/SNR weight audit and behavioral probe suite.")
    parser.add_argument("--base_model", default="Qwen/Qwen3-14B")
    parser.add_argument("--tuned_model", default=None)
    parser.add_argument("--top_fraction", type=float, default=0.70)
    parser.add_argument("--freeze_overdrifted_z", type=float, default=2.0)
    parser.add_argument("--run_probes", action="store_true")
    parser.add_argument("--probe_model", default=None, help="Model path/repo to probe (defaults to --tuned_model or --base_model).")
    parser.add_argument("--out", default="layer_audit_report.json")
    args = parser.parse_args()

    report = run_layer_audit_hf(
        base_model_id=args.base_model,
        tuned_model_id=args.tuned_model,
        top_fraction=args.top_fraction,
        freeze_overdrifted_z=args.freeze_overdrifted_z,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved layer audit report to {out_path}")
    print(f"Recommended layers ({len(report['recommended_layers'])}/{report.get('total_layers')}): {report['recommended_layers']}")
    print(f"Frozen (over-drifted/collapsed) layers: {report['frozen_layers']}")

    if args.run_probes:
        target_probe_model = args.probe_model or args.tuned_model or args.base_model
        report["probe_eval"] = run_probe_evaluation_hf(
            target_probe_model,
            fallback_tokenizer_id=args.base_model,
        )
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        pe = report["probe_eval"]
        print(f"Behavioral Probe Pass Rate ({pe['model']}): {pe['pass_count']}/{pe['total']} ({pe['pass_rate']*100:.1f}%)")


if __name__ == "__main__":
    main()
