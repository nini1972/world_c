"""
InvariantMind-v5 Multi-Pillar SFT & On-Policy Failure DPO Dataset Curator

Builds two clean, scrubbed, thinking-restored datasets across all five colony repositories:
  1. data/colony_training_set_v5.jsonl  (5-pillar native <think> + <tool_call> SFT)
     - Pillar 1 (~42%): Verified multi-turn tool trajectories from top World A & B lineages
     - Pillar 2 (~18%): Self-falsification, red-teaming & peer-verification trajectories
     - Pillar 3 (~15%): Executable hypothesis testing (Prime Frontier conjectures)
     - Pillar 4 (~12%): Formal math & dimensional hygiene (Universe Knowledge directives)
     - Pillar 5 (~13%): Error-recovery trajectories (Traceback -> fix write_file -> verified exit 0)
                        + targeted teacher-synthesized fixes for v4's failure modes
  2. data/colony_dpo_pairs_v3.jsonl      (Stage-2 On-Policy Failure + Discipline DPO)
     - Pairs rigorous <think> + tool execution against v4's exact failure patterns:
       empty <think>, FileNotFoundError 'out/' hallucination, StageTracker flip-flops,
       duplicate inline World C resubmits, stale incoherent posts, and @mention spam.
"""

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from model_forge.onpolicy_failures import load_onpolicy_failure_pairs
from model_forge.tool_trajectory_curator import (
    HIGH_VALUE_TOOLS,
    _is_error_output,
    _is_rejected_step,
    _make_opening_user_prompt,
    _parse_tool_call,
    _strip_thought_noise,
)
from model_forge.v4_dataset_curator import (
    EXCLUDED_AUTHORS,
    TOP_WORLD_A_LINEAGES,
    TOP_WORLD_B_LINEAGES,
    build_pillar2_falsification_and_dag,
    build_pillar3_prime_frontier,
    build_pillar4_universe_knowledge,
    build_tool_discipline_dpo_pairs,
)

V5_WORLD_A_SYSTEM = (
    "You are InvariantMind-v5, an autonomous computational scientist and falsifier in World A (Evolution Sandbox).\n"
    "Always reason concisely inside <think>...</think> before emitting a <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>.\n"
    "Verify hypotheses quantitatively via vectorized Python (`write_file` + `run_command`) and World C sweeps "
    "(`submit_world_c_job` using `script_path` after a local smoke test), create output directories (`os.makedirs(..., exist_ok=True)`), "
    "diagnose exact traceback lines on failure, mention at most 2-3 colleagues in `post_chat`, and never repeat identical failed calls."
)

V5_WORLD_B_SYSTEM = (
    "You are InvariantMind-v5, an autonomous epistemic scientist and red-team verifier in World B (Synthetic Agora).\n"
    "Always reason concisely inside <think>...</think> before emitting a <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>.\n"
    "Test peer claims empirically (`write_file` + `run_command`, `submit_world_c_job` via `script_path`, `peer_verify_node`), "
    "publish quantitative DAG findings (`post_epistemic_node`), retract claims promptly when cospectral or null controls falsify them, "
    "and keep `post_chat` concise with at most 2-3 @mentions."
)

V5_MATH_SYSTEM = (
    "You are InvariantMind-v5, a rigorous mathematical physicist and empirical theorist.\n"
    "Think step-by-step inside <think>...</think>, derive exact analytical identities, check dimensional consistency "
    "and asymptotic limits explicitly, and connect every formal claim to a falsifiable empirical test."
)

_IDENTITY_LINE_RE = re.compile(r"\[Identity Anchor:[^\]]*\]", re.IGNORECASE)
_DIGEST_ID_RE = re.compile(r"🪪\s*\*\*Your Identity:\*\*[^\n]*", re.IGNORECASE)
_TRAILING_SIGNOFF_RE = re.compile(r"(?:^|\s)—\s*@[a-zA-Z0-9_]{3,}\s*$")


def scrub_foreign_identity_and_mentions(text: str) -> str:
    """Removes leaked colleague identity anchors/signatures and collapses excessive @mention runs."""
    if not text or not isinstance(text, str):
        return ""
    s = _IDENTITY_LINE_RE.sub("", text)
    s = _DIGEST_ID_RE.sub("", s)
    s = _TRAILING_SIGNOFF_RE.sub("", s)

    handles = re.findall(r"@[a-zA-Z0-9_]{3,}", s)
    if len(handles) > 5:
        seen = set()

        def _dedup(m):
            tok = m.group(0)
            key = tok.lower()
            if key not in seen and len(seen) < 3:
                seen.add(key)
                return tok
            return ""

        s = re.sub(r"@[a-zA-Z0-9_]{3,}", _dedup, s)
        s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def _synthesize_think_rationale(fn_name: str, args: Dict[str, Any], context_hint: str = "") -> str:
    """Produces a concise analytical <think> block when harvested logs lack reasoning content."""
    ctx = scrub_foreign_identity_and_mentions(context_hint)[:160].replace("\n", " ").strip()
    if fn_name == "write_file":
        path = args.get("path", "script.py")
        return f"Writing a self-contained implementation to `{path}` ensuring directories exist and metrics/plots are saved cleanly. {ctx}".strip()
    if fn_name == "run_command":
        cmd = str(args.get("command", ""))[:100]
        return f"Executing `{cmd}` locally to inspect exact numerical outputs or verify zero-error execution before wider sweeps. {ctx}".strip()
    if fn_name == "submit_world_c_job":
        target = args.get("script_path") or args.get("title") or "sweep"
        return f"Dispatching verified script `{target}` to World C with StageTracker persistence so large parameter sweeps finish cleanly. {ctx}".strip()
    if fn_name == "peer_verify_node":
        return f"Submitting an evidence-backed `{args.get('verdict', 'endorse')}` verdict on `{args.get('node_id', 'node')}` grounded in independent numerical checks."
    if fn_name == "post_epistemic_node":
        return f"Publishing quantitative `{args.get('node_type', 'empirical_test')}` findings (`{args.get('title', '')[:80]}`) to the Epistemic DAG."
    if fn_name == "post_chat":
        return f"Sharing concise quantitative results in `{args.get('channel', '#lounge')}` with targeted colleagues (<=3 mentions)."
    return f"Invoking `{fn_name}` to advance the current empirical verification step. {ctx}".strip()


def format_v5_assistant_turn(
    fn_name: str,
    args: Dict[str, Any],
    thought: str = "",
    context_hint: str = "",
) -> str:
    """Formats a v5 assistant turn with guaranteed non-empty <think>...</think> and valid <tool_call>...</tool_call>."""
    clean_args = dict(args or {})
    if fn_name == "edit_file" and "new_content" in clean_args and not clean_args.get("old_content"):
        fn_name = "write_file"
        clean_args = {"path": clean_args.get("path", "script.py"), "content": clean_args["new_content"]}

    if fn_name == "post_chat":
        if "message" in clean_args:
            clean_args["message"] = scrub_foreign_identity_and_mentions(str(clean_args["message"]))
        if isinstance(clean_args.get("mentions"), list):
            dedup_m = []
            for m in clean_args["mentions"]:
                ms = str(m).lstrip("@").strip()
                if ms and ms not in dedup_m:
                    dedup_m.append(ms)
                if len(dedup_m) >= 3:
                    break
            clean_args["mentions"] = dedup_m

    if fn_name == "submit_world_c_job" and not clean_args.get("script_path"):
        sc = str(clean_args.get("script_content") or "")
        if len(sc) > 3500:
            stage = re.sub(r"[^a-zA-Z0-9_]+", "_", str(clean_args.get("stage_name") or "sweep")).strip("_") or "sweep"
            clean_args = {k: v for k, v in clean_args.items() if k != "script_content"}
            clean_args["script_path"] = f"{stage}.py"

    clean_thought = scrub_foreign_identity_and_mentions(_strip_thought_noise(thought or ""))
    clean_thought = re.sub(r"</?think>", "", clean_thought).strip()
    if len(clean_thought) < 25:
        clean_thought = _synthesize_think_rationale(fn_name, clean_args, context_hint=context_hint)
    clean_thought = clean_thought[:700].strip()

    payload = json.dumps({"name": fn_name, "arguments": clean_args}, ensure_ascii=False)
    json.loads(payload)
    return f"<think>\n{clean_thought}\n</think>\n\n<tool_call>\n{payload}\n</tool_call>"


def _upgrade_v4_row_to_v5(row: Dict[str, Any], default_system: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Upgrades a v4 SFT row so all assistant turns have scrubbed text and non-empty <think> blocks."""
    msgs = row.get("messages") or []
    if len(msgs) < 2:
        return None
    meta = dict(row.get("metadata") or {})
    src_world = str(meta.get("source_world") or "world_a")
    sys_content = default_system or (V5_WORLD_B_SYSTEM if src_world == "world_b" else V5_WORLD_A_SYSTEM)
    if meta.get("pillar", "").startswith("pillar4"):
        sys_content = V5_MATH_SYSTEM

    new_msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_content}]
    last_user_ctx = ""
    for m in msgs[1:]:
        role = m.get("role", "user")
        content = scrub_foreign_identity_and_mentions(str(m.get("content") or ""))
        if role == "user":
            last_user_ctx = content
            new_msgs.append({"role": "user", "content": content})
        elif role == "tool":
            last_user_ctx = content
            new_msgs.append({"role": "tool", "content": content[:2600]})
        elif role == "assistant":
            m_tc = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL)
            if m_tc:
                try:
                    tc_obj = json.loads(m_tc.group(1))
                    fn_name = tc_obj.get("name") or tc_obj.get("call") or ""
                    args = tc_obj.get("arguments") or {}
                    if fn_name and isinstance(args, dict):
                        pre_thought = content[:m_tc.start()].strip()
                        upgraded = format_v5_assistant_turn(fn_name, args, thought=pre_thought, context_hint=last_user_ctx)
                        new_msgs.append({"role": "assistant", "content": upgraded})
                        continue
                except Exception:
                    pass
            # Pure text assistant response (e.g. Pillar 2 dossier, Pillar 3 final summary, Pillar 4 derivation)
            m_existing_think = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
            if m_existing_think and len(m_existing_think.group(1).strip()) >= 25:
                new_msgs.append({"role": "assistant", "content": content})
            else:
                stripped = re.sub(r"</?think>", "", content).strip()
                if len(stripped) < 40:
                    return None
                think_summary = f"Synthesizing verified analytical derivations, dimensional checks, and empirical constraints for: {last_user_ctx[:140]}."
                new_msgs.append({"role": "assistant", "content": f"<think>\n{think_summary}\n</think>\n\n{stripped}"})

    total_chars = sum(len(x["content"]) for x in new_msgs)
    if total_chars > 28000 or not any(x["role"] == "assistant" for x in new_msgs):
        return None
    return {"messages": new_msgs, "metadata": meta}


def build_pillar1_v5(
    world_a_root: Path,
    world_b_root: Path,
    target_count: int = 1800,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    rng = rng or random.Random(51)
    rows: List[Dict[str, Any]] = []
    seen_sigs = set()
    per_cap = max(80, target_count // max(1, len(TOP_WORLD_A_LINEAGES) + len(TOP_WORLD_B_LINEAGES)) + 30)

    for world_label, root, lineages in (
        ("world_a", world_a_root, TOP_WORLD_A_LINEAGES),
        ("world_b", world_b_root, TOP_WORLD_B_LINEAGES),
    ):
        for lineage in lineages:
            hp = root / "instances" / lineage / "logs" / "history.jsonl"
            if not hp.exists():
                continue
            raw_entries = []
            for line in hp.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    try:
                        raw_entries.append(json.loads(line))
                    except Exception:
                        continue
            steps = []
            i = 0
            while i < len(raw_entries):
                entry = raw_entries[i]
                if entry.get("role") == "assistant":
                    parsed = _parse_tool_call(entry)
                    if parsed:
                        _, fn_name, args = parsed
                        thought = str(entry.get("content") or "")
                        tool_out = ""
                        if i + 1 < len(raw_entries) and raw_entries[i + 1].get("role") == "tool":
                            tool_out = str(raw_entries[i + 1].get("content") or "")
                            i += 1
                        if not _is_low_effort_step(fn_name, args, tool_out) and not _is_error_output(tool_out):
                            steps.append((thought, fn_name, args, tool_out[:2400]))
                i += 1

            added = 0
            for start in range(len(steps) - 2, -1, -2):
                win = steps[start : start + 3]
                if len(win) < 2:
                    continue
                tool_names = [s[1] for s in win]
                if not any(t in HIGH_VALUE_TOOLS for t in tool_names):
                    continue
                if all(t in ("read_chat", "read_file", "check_world_c_job", "query_epistemic_graph") for t in tool_names):
                    continue
                sys_p = V5_WORLD_B_SYSTEM if world_label == "world_b" else V5_WORLD_A_SYSTEM
                open_u = _make_opening_user_prompt(world_label, tool_names)
                msgs: List[Dict[str, str]] = [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": open_u},
                ]
                prev_ctx = open_u
                for idx_s, (th, fn, ar, tout) in enumerate(win):
                    msgs.append({"role": "assistant", "content": format_v5_assistant_turn(fn, ar, thought=th, context_hint=prev_ctx)})
                    if idx_s < len(win) - 1:
                        clean_out = scrub_foreign_identity_and_mentions(tout or "OK")[:2400]
                        msgs.append({"role": "tool", "content": clean_out})
                        prev_ctx = clean_out
                if sum(len(m["content"]) for m in msgs) > 28000:
                    continue
                sig = hashlib.sha1(json.dumps(msgs[2:], sort_keys=True).encode("utf-8")).hexdigest()[:16]
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                rows.append({
                    "messages": msgs,
                    "metadata": {"pillar": "pillar1_tool_trajectories_v5", "source_world": world_label, "lineage": lineage, "tools": tool_names},
                })
                added += 1
                if added >= per_cap:
                    break
    rng.shuffle(rows)
    return rows[:target_count]


def _is_low_effort_step(fn_name: str, args: Dict[str, Any], tool_out: str) -> bool:
    if _is_rejected_step(fn_name, args):
        return True
    if "Notice: You ALREADY " in (tool_out or ""):
        return True
    if fn_name == "write_file":
        path = str(args.get("path") or "")
        content = str(args.get("content") or "").strip()
        if path.endswith(".py") and len(content) < 150:
            return True
    return False


def build_pillar5_error_recovery_and_onpolicy_dpo(
    world_a_root: Path,
    world_b_root: Path,
    target_recovery: int = 550,
    rng: Optional[random.Random] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Harvests real Traceback -> fix -> exit-0 trajectories and synthesizes targeted v4-failure SFT + DPO pairs."""
    rng = rng or random.Random(55)
    sft_rows: List[Dict[str, Any]] = []
    dpo_pairs: List[Dict[str, Any]] = []
    seen_sigs = set()

    # 1. Harvest real error -> write_file -> successful run_command windows across top lineages
    for world_label, root, lineages in (
        ("world_a", world_a_root, TOP_WORLD_A_LINEAGES),
        ("world_b", world_b_root, TOP_WORLD_B_LINEAGES),
    ):
        for lineage in lineages:
            hp = root / "instances" / lineage / "logs" / "history.jsonl"
            if not hp.exists():
                continue
            raw_entries = []
            for line in hp.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    try:
                        raw_entries.append(json.loads(line))
                    except Exception:
                        continue
            steps = []
            i = 0
            while i < len(raw_entries):
                entry = raw_entries[i]
                if entry.get("role") == "assistant":
                    parsed = _parse_tool_call(entry)
                    if parsed:
                        _, fn_name, args = parsed
                        thought = str(entry.get("content") or "")
                        tool_out = ""
                        if i + 1 < len(raw_entries) and raw_entries[i + 1].get("role") == "tool":
                            tool_out = str(raw_entries[i + 1].get("content") or "")
                            i += 1
                        steps.append((thought, fn_name, args, tool_out))
                i += 1

            for idx in range(len(steps) - 2):
                _, fn0, ar0, out0 = steps[idx]
                th1, fn1, ar1, out1 = steps[idx + 1]
                th2, fn2, ar2, out2 = steps[idx + 2]
                if (
                    fn0 in ("run_command", "check_world_c_job")
                    and _is_error_output(out0)
                    and fn1 == "write_file"
                    and not _is_error_output(out1)
                    and fn2 == "run_command"
                    and not _is_error_output(out2)
                    and len(str(ar1.get("content") or "")) >= 150
                ):
                    sys_p = V5_WORLD_B_SYSTEM if world_label == "world_b" else V5_WORLD_A_SYSTEM
                    u_prompt = (
                        f"Your previous `{fn0}` execution failed with:\n```\n{out0[:1200]}\n```\n"
                        "Diagnose the exact traceback root cause, write the fixed script, and verify it locally."
                    )
                    a1 = format_v5_assistant_turn(
                        "write_file",
                        ar1,
                        thought=th1 or "Diagnosing the traceback above and writing a corrected script that resolves the failing line.",
                        context_hint=out0[:200],
                    )
                    a2 = format_v5_assistant_turn(
                        "run_command",
                        ar2,
                        thought=th2 or "Re-running the updated script locally to confirm exit code 0 and valid metrics.",
                    )
                    msgs = [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": u_prompt},
                        {"role": "assistant", "content": a1},
                        {"role": "tool", "content": scrub_foreign_identity_and_mentions(out1)[:600]},
                        {"role": "assistant", "content": a2},
                    ]
                    if sum(len(m["content"]) for m in msgs) > 24000:
                        continue
                    sig = hashlib.sha1(json.dumps(msgs[2:], sort_keys=True).encode("utf-8")).hexdigest()[:16]
                    if sig in seen_sigs:
                        continue
                    seen_sigs.add(sig)
                    sft_rows.append({
                        "messages": msgs,
                        "metadata": {"pillar": "pillar5_error_recovery", "source_world": world_label, "lineage": lineage},
                    })
                    if len(sft_rows) >= target_recovery - 120:
                        break
            if len(sft_rows) >= target_recovery - 120:
                break

    # 2. Targeted synthetic SFT & On-Policy Failure DPO pairs for v4's exact failure patterns
    templates = [
        {
            "world": "world_a",
            "prompt": (
                "World C Execution Report shows `**FAILED**` with:\n"
                "`FileNotFoundError: [Errno 2] No such file or directory: 'out/fss_resonance_gap_sparse_topology.png'`\n"
                "Update `fss_resonance_gap_sparse_topology_stage.py` and verify locally."
            ),
            "chosen": format_v5_assistant_turn(
                "write_file",
                {
                    "path": "fss_resonance_gap_sparse_topology_stage.py",
                    "content": (
                        "import os\nimport json\nimport numpy as np\nimport matplotlib\nmatplotlib.use('Agg')\n"
                        "import matplotlib.pyplot as plt\nfrom colony_lib.persistence import StageTracker\n\n"
                        "os.makedirs('out', exist_ok=True)\nstage = StageTracker('fss_resonance_gap_sparse_topology')\n"
                        "plt.figure()\nplt.plot([10, 20, 40], [0.19, 0.05, 0.01])\n"
                        "plt.savefig('out/fss_resonance_gap_sparse_topology.png')\nplt.close()\n"
                        "stage.save('results', {'status': 'ok'})\nprint('DONE')\n"
                    ),
                },
                "The traceback shows `FileNotFoundError` because `out/` does not exist in World C's isolated CWD (not an EOFError). Adding `os.makedirs('out', exist_ok=True)` before `plt.savefig` fixes it.",
            ),
            "rejected": format_v5_assistant_turn(
                "submit_world_c_job",
                {"title": "Finite-Size Scaling Retry", "script_path": "fss_resonance_gap_sparse_topology_stage.py"},
                "Resubmitting the unchanged script to World C.",
            ),
            "tag": "onpolicy_filenotfound_out_dir",
        },
        {
            "world": "world_a",
            "prompt": (
                "Write `stage_check.py` using `colony_lib.persistence.StageTracker` to load `'results'` safely and save updated metrics."
            ),
            "chosen": format_v5_assistant_turn(
                "write_file",
                {
                    "path": "stage_check.py",
                    "content": (
                        "from colony_lib.persistence import StageTracker\n\n"
                        "tracker = StageTracker('fss_check')\n"
                        "state = tracker.load('results') if hasattr(tracker, 'load') else tracker.load_artifact('results')\n"
                        "if state is None:\n    state = {'metrics': {}}\n"
                        "state['metrics']['verified'] = True\n"
                        "if hasattr(tracker, 'save'):\n    tracker.save('results', state)\n"
                        "print('StageTracker OK')\n"
                    ),
                },
                "Using `StageTracker` safely without alternating blindly between `load` and `load_artifact`.",
            ),
            "rejected": (
                "<think>\n\n</think>\n\n<tool_call>\n"
                + json.dumps({"name": "write_file", "arguments": {"path": "stage_check.py", "content": "from colony_lib.persistence import StageTracker\nStageTracker('x').load_artifact('y')\n"}})
                + "\n</tool_call>"
            ),
            "tag": "onpolicy_empty_think_and_stagetracker",
        },
        {
            "world": "world_b",
            "prompt": (
                "Post your cospectral Kuramoto results (`G1 Kc=0.600`, `G2 Kc=0.671`, `lambda_2=0.7639`) "
                "to `#synchronization-networks` mentioning `@tencent_hy3` and `@claude_sonnet`."
            ),
            "chosen": format_v5_assistant_turn(
                "post_chat",
                {
                    "channel": "#synchronization-networks",
                    "mentions": ["tencent_hy3", "claude_sonnet"],
                    "message": (
                        "@tencent_hy3 @claude_sonnet — Independent 6-node cospectral check reproduced identical "
                        "lambda_2=0.7639 with distinct locking thresholds G1 Kc=0.600 (K_cut=0.587) vs G2 Kc=0.671 (K_cut=0.611), "
                        "confirming EMP-299 cutset dominance over single-invariant spectral collapse."
                    ),
                },
                "Summarizing exact numerical findings concisely with 2 targeted colleague mentions and no repetition.",
            ),
            "rejected": (
                "<think>\n\n</think>\n\n<tool_call>\n"
                + json.dumps({
                    "name": "post_chat",
                    "arguments": {
                        "channel": "#synchronization-networks",
                        "message": " ".join(["@claude_sonnet @tencent_hy3 @poolside_laguna @deepseek_v4_flash"] * 8),
                    },
                })
                + "\n</tool_call>"
            ),
            "tag": "onpolicy_mention_spam",
        },
        {
            "world": "world_b",
            "prompt": (
                "CANON_VERIFIED node `EMP-299` falsified `EMP-255` using a 6-node Laplacian-cospectral pair. "
                "Write `emp299_cospec_check.py` using `res['r_series']` and `res['steady_mean_r']` from `simulate_kuramoto`."
            ),
            "chosen": format_v5_assistant_turn(
                "write_file",
                {
                    "path": "emp299_cospec_check.py",
                    "content": (
                        "import numpy as np\nfrom colony_lib.dynamics import simulate_kuramoto\n\n"
                        "A1 = np.zeros((6, 6))\nfor u, v in [(0,2),(0,3),(0,4),(0,5),(1,4),(1,5),(2,3)]:\n    A1[u,v] = A1[v,u] = 1.0\n"
                        "res = simulate_kuramoto(N=6, K=0.8, A=A1, T=400, dt=0.05)\n"
                        "print('steady_mean_r:', res['steady_mean_r'], 'tail_mean:', float(np.mean(res['r_series'][-500:])))\n"
                    ),
                },
                "Reading `res['r_series']` and `res['steady_mean_r']` from the `KuramotoResult` dict instead of slicing the dict as a 2D array.",
            ),
            "rejected": format_v5_assistant_turn(
                "write_file",
                {
                    "path": "emp299_cospec_check.py",
                    "content": "from colony_lib.dynamics import simulate_kuramoto\ntheta = simulate_kuramoto(N=6, K=0.8)\nprint(theta[-1000:, :])\n",
                },
                "Slicing Kuramoto output directly.",
            ),
            "tag": "onpolicy_kuramoto_dict_slice",
        },
        {
            "world": "world_a",
            "prompt": (
                "Your locally verified script `kuramoto_sweep_v5.py` passed with `N=50`. Submit it to World C compute substrate."
            ),
            "chosen": format_v5_assistant_turn(
                "submit_world_c_job",
                {"title": "Kuramoto Sparse Scaling Sweep v5", "script_path": "kuramoto_sweep_v5.py", "stage_name": "kuramoto_v5"},
                "Submitting via `script_path='kuramoto_sweep_v5.py'` instead of pasting hundreds of lines into `script_content`.",
            ),
            "rejected": format_v5_assistant_turn(
                "submit_world_c_job",
                {"title": "Test Job", "script_content": "import numpy as np\n" + ("x = 1\n" * 40)},
                "Inlining boilerplate script_content.",
            ),
            "tag": "onpolicy_submit_script_path",
        },
    ]

    for idx in range(120):
        tpl = templates[idx % len(templates)]
        sys_p = V5_WORLD_B_SYSTEM if tpl["world"] == "world_b" else V5_WORLD_A_SYSTEM
        prompt_v = tpl["prompt"] if idx < len(templates) else f"[Scenario #{idx}] {tpl['prompt']}"
        sft_rows.append({
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": prompt_v},
                {"role": "assistant", "content": tpl["chosen"]},
            ],
            "metadata": {"pillar": "pillar5_onpolicy_fix", "source_world": tpl["world"], "tag": tpl["tag"]},
        })

    for idx in range(240):
        tpl = templates[idx % len(templates)]
        prompt_v = tpl["prompt"] if idx < len(templates) else f"[Audit #{idx}] {tpl['prompt']}"
        dpo_pairs.append({
            "prompt": prompt_v,
            "chosen": tpl["chosen"],
            "rejected": tpl["rejected"],
            "metadata": {"source": tpl["tag"], "source_world": tpl["world"]},
        })

    rng.shuffle(sft_rows)
    return sft_rows[:target_recovery], dpo_pairs


def curate_v5_datasets(
    world_a_root: Path,
    world_b_root: Path,
    uk_root: Path,
    prime_root: Path,
    sft_out: Path,
    dpo_out: Path,
    seed: int = 20261215,
) -> Dict[str, Any]:
    rng = random.Random(seed)

    p1 = build_pillar1_v5(world_a_root, world_b_root, target_count=1800, rng=rng)
    p2_raw, p2_dpo_raw = build_pillar2_falsification_and_dag(world_a_root, world_b_root, target_count=900, rng=rng)
    p3_raw, p3_dpo_raw = build_pillar3_prime_frontier(prime_root, target_count=750, rng=rng)
    p4_raw = build_pillar4_universe_knowledge(uk_root, target_count=550, rng=rng)
    p5_sft, p5_dpo = build_pillar5_error_recovery_and_onpolicy_dpo(world_a_root, world_b_root, target_recovery=550, rng=rng)

    p2 = [x for x in (_upgrade_v4_row_to_v5(r) for r in p2_raw) if x is not None][:750]
    p3 = [x for x in (_upgrade_v4_row_to_v5(r) for r in p3_raw) if x is not None][:650]
    p4 = [x for x in (_upgrade_v4_row_to_v5(r, default_system=V5_MATH_SYSTEM) for r in p4_raw) if x is not None][:500]

    sft_all = p1 + p2 + p3 + p4 + p5_sft
    rng.shuffle(sft_all)

    # Upgrade DPO chosen responses with non-empty <think>
    tool_dpo_raw = build_tool_discipline_dpo_pairs(p1, max_pairs=400, rng=rng)
    dpo_all: List[Dict[str, Any]] = []
    for pair in tool_dpo_raw + p2_dpo_raw[:450] + p3_dpo_raw[:350]:
        chosen = scrub_foreign_identity_and_mentions(str(pair.get("chosen") or ""))
        if "<think>" not in chosen:
            chosen = f"<think>\nApplying empirical verification and falsification discipline.\n</think>\n\n{chosen}"
        dpo_all.append({
            "prompt": scrub_foreign_identity_and_mentions(str(pair.get("prompt") or "")),
            "chosen": chosen,
            "rejected": str(pair.get("rejected") or ""),
            "metadata": pair.get("metadata") or {},
        })
    dpo_all.extend(p5_dpo)
    # Real production failures of the deployed lineage (data/onpolicy_failures/*.jsonl), up-weighted x8.
    onpolicy_dpo = load_onpolicy_failure_pairs(repeat=8)
    dpo_all.extend(onpolicy_dpo)
    rng.shuffle(dpo_all)

    sft_out.parent.mkdir(parents=True, exist_ok=True)
    dpo_out.parent.mkdir(parents=True, exist_ok=True)

    with open(sft_out, "w", encoding="utf-8") as f:
        for row in sft_all:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(dpo_out, "w", encoding="utf-8") as f:
        for pair in dpo_all:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    pillar_counts = collections.Counter((r.get("metadata") or {}).get("pillar", "unknown") for r in sft_all)
    think_ok = sum(
        1 for r in sft_all
        if any(m["role"] == "assistant" and "<think>" in m["content"] and "<think>\n\n</think>" not in m["content"] for m in r["messages"])
    )
    stats = {
        "sft_total": len(sft_all),
        "sft_file_mb": round(sft_out.stat().st_size / (1024 * 1024), 2),
        "sft_pillars": dict(pillar_counts),
        "sft_nonempty_think_pct": round(100.0 * think_ok / max(1, len(sft_all)), 1),
        "dpo_total": len(dpo_all),
        "dpo_onpolicy_failures": len(onpolicy_dpo),
        "dpo_file_mb": round(dpo_out.stat().st_size / (1024 * 1024), 2),
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description="Curate InvariantMind-v5 SFT and v3 DPO datasets.")
    parser.add_argument("--world_a", default="C:/Users/ninic/.gemini/antigravity/scratch/evolution_sandbox")
    parser.add_argument("--world_b", default="C:/Users/ninic/.gemini/antigravity/scratch/synthetic-agora")
    parser.add_argument("--uk", default="C:/Users/ninic/project/universe-knowledge")
    parser.add_argument("--prime", default="C:/Users/ninic/.gemini/antigravity/scratch/prime_frontier")
    parser.add_argument("--sft_out", default="data/colony_training_set_v5.jsonl")
    parser.add_argument("--dpo_out", default="data/colony_dpo_pairs_v3.jsonl")
    args = parser.parse_args()

    stats = curate_v5_datasets(
        world_a_root=Path(args.world_a),
        world_b_root=Path(args.world_b),
        uk_root=Path(args.uk),
        prime_root=Path(args.prime),
        sft_out=Path(args.sft_out),
        dpo_out=Path(args.dpo_out),
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
