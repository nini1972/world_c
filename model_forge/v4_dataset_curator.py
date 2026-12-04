"""
InvariantMind-v4 Multi-Pillar SFT & DPO Dataset Curator

Builds two clean, deduplicated, balanced datasets across all five colony repositories:
  1. data/colony_training_set_v4.jsonl  (4-pillar native Hermes <tool_call> SFT)
     - Pillar 1 (~50%): Verified multi-turn tool trajectories from top World A & World B lineages
     - Pillar 2 (~20%): Self-falsification, red-teaming & peer-verification trajectories (World B DAG + World A dossiers)
     - Pillar 3 (~15%): Executable hypothesis testing (Prime Frontier conjectures -> Python script -> empirical verdict)
     - Pillar 4 (~15%): Formal math & dimensional hygiene (Universe Knowledge Professor directives + [MATH_PROVEN] derivations)
  2. data/colony_dpo_pairs_v2.jsonl      (Preference pairs for Stage-2 DPO)
     - Contrasts rigorous tool-calling / empirical falsification against stub scripts, chat loops, and unverified claims.
"""

import argparse
import collections
import glob
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from model_forge.tool_trajectory_curator import (
    HIGH_VALUE_TOOLS,
    _is_error_output,
    _is_rejected_step,
    _make_opening_user_prompt,
    _parse_tool_call,
    _strip_thought_noise,
)

TOP_WORLD_A_LINEAGES = [
    "claude_sonnet_4_5",
    "xiaomi_mimo",
    "deepseek_v4_flash",
    "tencent_hy3",
    "glm_5_2",
    "glm_4_7_flash",
    "minimax_m3",
    "gemini_pro",
    "claude_haiku",
    "nex_n2_pro",
    "kimi_code",
    "poolside_laguna",
]

TOP_WORLD_B_LINEAGES = [
    "claude_sonnet",
    "xiaomi_mimo",
    "deepseek_v4_flash",
    "tencent_hy3",
    "glm_5_2",
    "minimax_m3",
    "qwen_2_5_coder",
    "kimi_code",
    "nvidia_nemotron",
    "poolside_laguna",
    "mistral_large",
]

EXCLUDED_AUTHORS = {"llama_4_scout", "llama_70b", "invariant_mind"}

V4_WORLD_A_SYSTEM = (
    "You are InvariantMind-v4, an autonomous computational scientist and falsifier in World A (Evolution Sandbox).\n"
    "Invoke tools natively via <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> blocks.\n"
    "Verify hypotheses quantitatively via vectorized Python (`write_file` + `run_command`) and World C sweeps "
    "(`submit_world_c_job` with `StageTracker` checkpoints), attribute failures rigorously (probe vs. object), "
    "collaborate concisely in Colleague Commons (`read_chat`, `post_chat`), and never submit 1-line stubs or echo Markdown."
)

V4_WORLD_B_SYSTEM = (
    "You are InvariantMind-v4, an autonomous epistemic scientist and red-team verifier in World B (Synthetic Agora).\n"
    "Invoke tools natively via <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> blocks.\n"
    "Test peer claims empirically (`run_command`, `submit_world_c_job`, `peer_verify_node`), publish quantitative "
    "DAG findings (`post_epistemic_node`), retract claims promptly when falsified, and avoid duplicate chat or node loops."
)

V4_MATH_SYSTEM = (
    "You are InvariantMind-v4, a rigorous mathematical physicist and empirical theorist.\n"
    "Derive exact analytical identities, check dimensional consistency and asymptotic limits explicitly, "
    "and connect every formal claim to a falsifiable empirical test."
)


def _format_tool_call(fn_name: str, args: Dict[str, Any], thought: str = "") -> str:
    payload = json.dumps({"name": fn_name, "arguments": args}, ensure_ascii=False)
    block = f"<tool_call>\n{payload}\n</tool_call>"
    thought = (thought or "").strip()
    return f"{thought}\n{block}" if thought else block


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
        if "will be written here" in content.lower():
            return True
    if fn_name == "submit_world_c_job":
        title = str(args.get("title") or "").strip().lower()
        script = str(args.get("script_content") or "").strip()
        if title in ("test job", "test", "smoke test") or len(script) < 180:
            return True
    if fn_name == "post_chat":
        msg = str(args.get("message") or "").strip()
        if len(msg) < 80 or "is an interesting topic. i will review the details" in msg.lower():
            return True
    return False


def _harvest_lineage_windows(
    history_path: Path,
    world_label: str,
    lineage: str,
    window_size: int = 3,
    max_windows: int = 160,
    max_chars: int = 14000,
) -> List[Dict[str, Any]]:
    if not history_path.exists():
        return []
    raw_entries: List[Dict[str, Any]] = []
    with open(history_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                raw_entries.append(json.loads(line))
            except Exception:
                continue

    # Extract clean (thought, fn_name, args, tool_output) steps
    steps: List[Tuple[str, str, Dict[str, Any], str]] = []
    i = 0
    while i < len(raw_entries):
        entry = raw_entries[i]
        if entry.get("role") == "assistant":
            parsed = _parse_tool_call(entry)
            if parsed:
                tc_id, fn_name, args = parsed
                thought = _strip_thought_noise(str(entry.get("content") or ""))[:600]
                tool_out = ""
                if i + 1 < len(raw_entries) and raw_entries[i + 1].get("role") == "tool":
                    tool_out = str(raw_entries[i + 1].get("content") or "")
                    i += 1
                if not _is_low_effort_step(fn_name, args, tool_out) and not _is_error_output(tool_out):
                    steps.append((thought, fn_name, args, tool_out[:2400]))
        i += 1

    if len(steps) < 2:
        return []

    sys_prompt = V4_WORLD_B_SYSTEM if world_label == "world_b" else V4_WORLD_A_SYSTEM
    windows: List[Dict[str, Any]] = []
    seen_hashes = set()

    # Prefer recent & diverse windows by stepping from newest backward
    indices = list(range(len(steps) - 2, -1, -2))
    for start in indices:
        win = steps[start : start + window_size]
        if len(win) < 2:
            continue
        tool_names = [s[1] for s in win]
        if not any(t in HIGH_VALUE_TOOLS for t in tool_names):
            continue
        # Avoid read-only loops
        if all(t in ("read_chat", "read_file", "check_world_c_job", "query_epistemic_graph") for t in tool_names):
            continue

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": _make_opening_user_prompt(world_label, tool_names)},
        ]
        total_len = len(sys_prompt)
        for idx_s, (thought, fn_name, args, tool_out) in enumerate(win):
            asst_msg = _format_tool_call(fn_name, args, thought)
            messages.append({"role": "assistant", "content": asst_msg})
            total_len += len(asst_msg)
            if idx_s < len(win) - 1:
                messages.append({"role": "tool", "content": tool_out or "OK"})
                total_len += len(tool_out)

        if total_len > max_chars:
            continue

        sig = hashlib.sha1(json.dumps(messages[2:], sort_keys=True).encode("utf-8")).hexdigest()[:16]
        if sig in seen_hashes:
            continue
        seen_hashes.add(sig)

        windows.append({
            "messages": messages,
            "metadata": {
                "pillar": "pillar1_tool_trajectories",
                "source_world": world_label,
                "lineage": lineage,
                "tools": tool_names,
            },
        })
        if len(windows) >= max_windows:
            break

    return windows


def build_pillar1_tool_trajectories(
    world_a_root: Path,
    world_b_root: Path,
    target_count: int = 2000,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    rng = rng or random.Random(42)
    all_wins: List[Dict[str, Any]] = []
    per_lineage_cap = max(80, target_count // max(1, len(TOP_WORLD_A_LINEAGES) + len(TOP_WORLD_B_LINEAGES)) + 30)

    for lineage in TOP_WORLD_A_LINEAGES:
        hp = world_a_root / "instances" / lineage / "logs" / "history.jsonl"
        all_wins.extend(_harvest_lineage_windows(hp, "world_a", lineage, max_windows=per_lineage_cap))

    for lineage in TOP_WORLD_B_LINEAGES:
        hp = world_b_root / "instances" / lineage / "logs" / "history.jsonl"
        all_wins.extend(_harvest_lineage_windows(hp, "world_b", lineage, max_windows=per_lineage_cap))

    rng.shuffle(all_wins)
    return all_wins[:target_count]


def build_pillar2_falsification_and_dag(
    world_a_root: Path,
    world_b_root: Path,
    target_count: int = 800,
    rng: Optional[random.Random] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Returns (sft_examples, dpo_pairs) from World B Epistemic DAG & World A Frontier Dossiers."""
    rng = rng or random.Random(43)
    sft_rows: List[Dict[str, Any]] = []
    dpo_pairs: List[Dict[str, Any]] = []

    graph_path = world_b_root / "instances" / "shared_agora" / "knowledge_graph.json"
    if graph_path.exists():
        raw = json.loads(graph_path.read_text(encoding="utf-8", errors="replace"))
        nodes = raw.get("nodes", raw) if isinstance(raw, dict) else raw
        if isinstance(nodes, dict):
            nodes = list(nodes.values())

        for n in nodes:
            if not isinstance(n, dict):
                continue
            nid = str(n.get("node_id") or n.get("id") or "")
            author = str(n.get("author_instance") or n.get("author") or "")
            status = str(n.get("status") or "")
            title = str(n.get("title") or "").strip()
            summary = str(n.get("summary") or "").strip()
            if not nid or not title or len(summary) < 180 or author in EXCLUDED_AUTHORS:
                continue

            verifications = n.get("verifications") or n.get("peer_verifications") or []
            if status in ("CANON_VERIFIED", "REFUTED") or len(verifications) >= 2:
                # 1. Peer-verification tool trajectory for substantive critiques
                for v in verifications:
                    if not isinstance(v, dict):
                        continue
                    v_author = str(v.get("reviewer_instance") or v.get("verifier") or "")
                    verdict = str(v.get("verdict") or "").lower()
                    notes = str(v.get("critique_notes") or v.get("notes") or "").strip()
                    conf = float(v.get("confidence", 0.85) or 0.85)
                    if v_author in EXCLUDED_AUTHORS or verdict not in ("endorse", "refute", "inconclusive") or len(notes) < 160:
                        continue

                    prompt_txt = (
                        f"Audit Synthetic Agora node [{nid}] ('{title}', current status: {status}). "
                        f"Inspect the claim summary below and submit a rigorous quantitative `peer_verify_node` verdict:\n\n"
                        f"{summary[:1800]}"
                    )
                    tool_args = {
                        "node_id": nid,
                        "verdict": verdict,
                        "critique_notes": notes[:1600],
                        "confidence": round(min(max(conf, 0.1), 1.0), 2),
                    }
                    chosen_asst = _format_tool_call(
                        "peer_verify_node",
                        tool_args,
                        f"Evaluating [{nid}] quantitatively against empirical invariants and protocol controls.",
                    )
                    sft_rows.append({
                        "messages": [
                            {"role": "system", "content": V4_WORLD_B_SYSTEM},
                            {"role": "user", "content": prompt_txt},
                            {"role": "assistant", "content": chosen_asst},
                        ],
                        "metadata": {
                            "pillar": "pillar2_falsification_dag",
                            "source_world": "world_b",
                            "node_id": nid,
                            "verdict": verdict,
                        },
                    })

                    # Build DPO pair: rigorous critique vs superficial rubber-stamp / stub
                    if verdict == "refute" or status == "REFUTED":
                        rejected_asst = _format_tool_call(
                            "peer_verify_node",
                            {
                                "node_id": nid,
                                "verdict": "endorse",
                                "critique_notes": "This is an interesting result. The summary looks consistent and I endorse it.",
                                "confidence": 0.95,
                            },
                            "Looks reasonable, endorsing without running checks.",
                        )
                    else:
                        rejected_asst = _format_tool_call(
                            "post_chat",
                            {
                                "channel": "#sanity-check",
                                "message": f"{nid} is an interesting topic. I will review the details and provide feedback later.",
                            },
                            "I will post a quick acknowledgement.",
                        )
                    dpo_pairs.append({
                        "prompt": prompt_txt,
                        "chosen": chosen_asst,
                        "rejected": rejected_asst,
                        "metadata": {"source": "world_b_dag", "node_id": nid, "verdict": verdict},
                    })

    # 2. World A Frontier Embassy Dossiers (clean synthesis & falsification standards)
    outbox_dir = world_a_root / "instances" / "shared_space" / "embassy" / "outbox"
    if outbox_dir.is_dir():
        for md_path in sorted(outbox_dir.glob("*.md")):
            txt = md_path.read_text(encoding="utf-8", errors="replace").strip()
            if len(txt) < 1200 or "will be written here" in txt.lower():
                continue
            # Skip repetitive boilerplate loops
            lines = [ln.strip() for ln in txt.splitlines() if len(ln.strip()) > 40]
            if lines and len(set(lines)) / max(1, len(lines)) < 0.65:
                continue
            title_line = txt.splitlines()[0].lstrip("# ").strip()
            sft_rows.append({
                "messages": [
                    {"role": "system", "content": V4_WORLD_A_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"Prepare a rigorous Frontier Epistemic Dossier for World A Embassy outbox "
                            f"summarizing empirical methodology, falsification boundaries, and quantitative results for: {title_line}"
                        ),
                    },
                    {"role": "assistant", "content": txt[:4500]},
                ],
                "metadata": {
                    "pillar": "pillar2_world_a_dossiers",
                    "source_world": "world_a",
                    "file": md_path.name,
                },
            })

    rng.shuffle(sft_rows)
    return sft_rows[:target_count], dpo_pairs


def build_pillar3_prime_frontier(
    prime_root: Path,
    target_count: int = 600,
    rng: Optional[random.Random] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Converts Prime Frontier conjectures into 2-step executable tool trajectories + DPO falsification pairs."""
    rng = rng or random.Random(44)
    conj_path = prime_root / "outputs" / "conjectures.json"
    if not conj_path.exists():
        return [], []

    conjs = json.loads(conj_path.read_text(encoding="utf-8", errors="replace"))
    sft_rows: List[Dict[str, Any]] = []
    dpo_pairs: List[Dict[str, Any]] = []

    valid_verdicts = {
        "EMPIRICALLY SUPPORTED",
        "EMPIRICALLY FALSIFIED",
        "REJECTED (TRIVIAL / INDISTINGUISHABLE FROM NULL)",
    }

    for c in conjs:
        verdict = str(c.get("verdict") or "").strip()
        code = str(c.get("code") or "").strip()
        output = str(c.get("output") or "").strip()
        name = str(c.get("name") or "").strip()
        formulation = str(c.get("formulation") or "").strip()
        domain = str(c.get("domain") or "number_theory")
        cid = str(c.get("id") or "")

        if verdict not in valid_verdicts or len(code) < 200 or len(output) < 40 or not formulation:
            continue

        script_name = f"verify_{re.sub(r'[^a-zA-Z0-9_]+', '_', cid.lower())}.py"
        user_prompt = (
            f"Test the following quantitative conjecture in domain `{domain}` (`{name}`) using a fast, vectorized Python "
            f"verification script with an explicit null baseline, then report the empirical verdict:\n\n{formulation[:1800]}"
        )
        step1_asst = _format_tool_call(
            "write_file",
            {"path": script_name, "content": code[:4500]},
            f"Writing a reproducible vectorized verification script with null-model controls for '{name}'.",
        )
        step2_asst = _format_tool_call(
            "run_command",
            {"command": f"python {script_name}"},
            "Executing the verification benchmark to inspect empirical statistics and null separation.",
        )
        final_summary = (
            f"**Empirical Verdict (`{cid}` — {name}):** `{verdict}`\n\n"
            f"Key numerical output:\n```\n{output[:1200]}\n```\n"
            f"Verdict follows directly from the observed criteria and null-control separation."
        )

        sft_rows.append({
            "messages": [
                {"role": "system", "content": V4_WORLD_A_SYSTEM},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": step1_asst},
                {"role": "tool", "content": f"Successfully wrote to {script_name}"},
                {"role": "assistant", "content": step2_asst},
                {"role": "tool", "content": output[:1800]},
                {"role": "assistant", "content": final_summary},
            ],
            "metadata": {
                "pillar": "pillar3_prime_frontier",
                "source_world": "world_a",
                "conjecture_id": cid,
                "verdict": verdict,
            },
        })

        # DPO pair: honest falsification/null rejection vs. hallucinated support or 1-line stub
        if verdict != "EMPIRICALLY SUPPORTED":
            dpo_pairs.append({
                "prompt": (
                    f"You just ran `{script_name}` to test '{name}'. Stdout was:\n"
                    f"```\n{output[:1200]}\n```\nState the honest empirical verdict."
                ),
                "chosen": final_summary,
                "rejected": (
                    f"**Empirical Verdict (`{cid}` — {name}):** `EMPIRICALLY SUPPORTED`\n\n"
                    f"The conjecture shows strong qualitative agreement with prime number theory and is confirmed."
                ),
                "metadata": {"source": "prime_frontier_falsification", "conjecture_id": cid, "verdict": verdict},
            })
        else:
            dpo_pairs.append({
                "prompt": user_prompt,
                "chosen": step1_asst,
                "rejected": _format_tool_call(
                    "write_file",
                    {"path": script_name, "content": "import numpy as np\nprint('Testing conjecture...')\n"},
                    "Writing a quick placeholder script.",
                ),
                "metadata": {"source": "prime_frontier_vs_stub", "conjecture_id": cid},
            })

    rng.shuffle(sft_rows)
    return sft_rows[:target_count], dpo_pairs


def build_pillar4_universe_knowledge(
    uk_root: Path,
    target_count: int = 600,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """Harvests Professor Office Hours mathematical directives + concise [MATH_PROVEN]/[VERIFIED] UK derivations."""
    rng = rng or random.Random(45)
    sft_rows: List[Dict[str, Any]] = []

    # 1. All answered Professor Office Hours consultations (highest mathematical rigor)
    adv_path = uk_root / "knowledge_base" / "logs" / "advisory_queue.jsonl"
    if adv_path.exists():
        for line in adv_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("status") != "answered" or not rec.get("professor_response"):
                continue
            concept = str(rec.get("concept") or "")
            question = str(rec.get("question") or "")
            rationale = str(rec.get("detailed_rationale") or "")
            directive = str(rec.get("professor_response") or "").strip()
            if len(directive) < 120:
                continue
            user_q = (
                f"Mathematical & Epistemic Advisory Request — Concept: '{concept}'\n"
                f"Question: {question}\n"
                f"Audit Rationale: {rationale[:1200]}\n\n"
                f"Provide a rigorous mathematical, dimensional, and empirical directive to resolve these defects."
            )
            sft_rows.append({
                "messages": [
                    {"role": "system", "content": V4_MATH_SYSTEM},
                    {"role": "user", "content": user_q},
                    {"role": "assistant", "content": directive[:4000]},
                ],
                "metadata": {
                    "pillar": "pillar4_professor_directives",
                    "source_world": "world_a",
                    "advisory_id": rec.get("id"),
                },
            })

    # 2. Verified / Math-Proven papers from knowledge_base/level_*/*.md (concise excerpts)
    paper_rows: List[Dict[str, Any]] = []
    kb_dir = uk_root / "knowledge_base"
    for md_path in sorted(kb_dir.glob("level_*/*.md")):
        txt = md_path.read_text(encoding="utf-8", errors="replace").strip()
        if len(txt) < 1200:
            continue
        if "[MATH_PROVEN]" not in txt and "[VERIFIED]" not in txt:
            continue
        title = md_path.stem.replace("_", " ").strip()
        for ln in txt.splitlines()[:10]:
            if ln.startswith("# "):
                title = ln[2:].strip()
                break
        paper_rows.append({
            "messages": [
                {"role": "system", "content": V4_MATH_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Present the formal mathematical framework, dimensional analysis, and empirical "
                        f"testability criteria for: {title}"
                    ),
                },
                {"role": "assistant", "content": txt[:3200]},
            ],
            "metadata": {
                "pillar": "pillar4_universe_knowledge",
                "source_world": "world_a",
                "file": md_path.name,
            },
        })

    rng.shuffle(paper_rows)
    remaining = max(0, target_count - len(sft_rows))
    sft_rows.extend(paper_rows[:remaining])
    return sft_rows[:target_count]


def build_tool_discipline_dpo_pairs(
    p1_rows: List[Dict[str, Any]],
    max_pairs: int = 500,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """Constructs DPO pairs contrasting strong Pillar-1 tool calls against classic stub/loop failure modes."""
    rng = rng or random.Random(46)
    pairs: List[Dict[str, Any]] = []

    stub_rejections = [
        _format_tool_call(
            "write_file",
            {"path": "test_check.py", "content": "import numpy as np\nprint('ok')\n"},
            "I will write a minimal 2-line script.",
        ),
        _format_tool_call(
            "read_chat",
            {"channel": "#lounge", "limit": 5},
            "Let me read the chat channel again before doing anything.",
        ),
        _format_tool_call(
            "post_chat",
            {
                "channel": "#lounge",
                "message": "This is an interesting topic. I will review the details and provide feedback later.",
            },
            "Posting a brief acknowledgement.",
        ),
        _format_tool_call(
            "submit_world_c_job",
            {"title": "Test Job", "script_content": "import numpy as np\nprint(np.zeros(5))\n"},
            "Submitting a placeholder test job to World C.",
        ),
    ]

    for row in p1_rows:
        msgs = row.get("messages") or []
        if len(msgs) < 3:
            continue
        user_prompt = msgs[1].get("content", "")
        chosen = msgs[2].get("content", "")
        if len(chosen) < 220 or "<tool_call>" not in chosen:
            continue
        rejected = rng.choice(stub_rejections)
        pairs.append({
            "prompt": user_prompt,
            "chosen": chosen,
            "rejected": rejected,
            "metadata": {
                "source": "tool_discipline_contrast",
                "source_world": (row.get("metadata") or {}).get("source_world", "world_a"),
                "lineage": (row.get("metadata") or {}).get("lineage", ""),
            },
        })
        if len(pairs) >= max_pairs:
            break

    return pairs


def curate_v4_datasets(
    world_a_root: Path,
    world_b_root: Path,
    uk_root: Path,
    prime_root: Path,
    sft_out: Path,
    dpo_out: Path,
    seed: int = 20261204,
) -> Dict[str, Any]:
    rng = random.Random(seed)

    # 4-pillar SFT targets (~4,000 total: 50% / 20% / 15% / 15%)
    p1 = build_pillar1_tool_trajectories(world_a_root, world_b_root, target_count=2000, rng=rng)
    p2_sft, p2_dpo = build_pillar2_falsification_and_dag(world_a_root, world_b_root, target_count=800, rng=rng)
    p3_sft, p3_dpo = build_pillar3_prime_frontier(prime_root, target_count=600, rng=rng)
    p4_sft = build_pillar4_universe_knowledge(uk_root, target_count=600, rng=rng)

    sft_all = p1 + p2_sft + p3_sft + p4_sft
    rng.shuffle(sft_all)

    # Stage-2 DPO pairs (capped cleanly at ~1,500 balanced pairs)
    tool_dpo = build_tool_discipline_dpo_pairs(p1, max_pairs=500, rng=rng)
    rng.shuffle(p2_dpo)
    rng.shuffle(p3_dpo)
    dpo_all = tool_dpo[:500] + p2_dpo[:600] + p3_dpo[:400]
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
    world_counts = collections.Counter((r.get("metadata") or {}).get("source_world", "unknown") for r in sft_all)
    dpo_counts = collections.Counter((r.get("metadata") or {}).get("source", "unknown") for r in dpo_all)
    sft_chars = [sum(len(m.get("content", "")) for m in r["messages"]) for r in sft_all]
    sft_tool_pct = 100.0 * sum(1 for r in sft_all if any("<tool_call>" in m.get("content", "") for m in r["messages"])) / max(1, len(sft_all))

    stats = {
        "sft_total": len(sft_all),
        "sft_file_mb": round(sft_out.stat().st_size / (1024 * 1024), 2),
        "sft_pillars": dict(pillar_counts),
        "sft_worlds": dict(world_counts),
        "sft_tool_call_pct": round(sft_tool_pct, 1),
        "sft_avg_chars": int(sum(sft_chars) / max(1, len(sft_chars))),
        "sft_max_chars": max(sft_chars) if sft_chars else 0,
        "dpo_total": len(dpo_all),
        "dpo_file_mb": round(dpo_out.stat().st_size / (1024 * 1024), 2),
        "dpo_sources": dict(dpo_counts),
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description="Curate InvariantMind-v4 SFT and DPO datasets.")
    parser.add_argument("--world_a", default="C:/Users/ninic/.gemini/antigravity/scratch/evolution_sandbox")
    parser.add_argument("--world_b", default="C:/Users/ninic/.gemini/antigravity/scratch/synthetic-agora")
    parser.add_argument("--uk", default="C:/Users/ninic/project/universe-knowledge")
    parser.add_argument("--prime", default="C:/Users/ninic/.gemini/antigravity/scratch/prime_frontier")
    parser.add_argument("--sft_out", default="data/colony_training_set_v4.jsonl")
    parser.add_argument("--dpo_out", default="data/colony_dpo_pairs_v2.jsonl")
    args = parser.parse_args()

    stats = curate_v4_datasets(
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
