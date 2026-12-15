import os
import json
import pytest

from model_forge.harvester import ColonyDataHarvester, ScientificEpisode
from model_forge.dataset_curator import DatasetCurator
from model_forge.architectures.invariant_mind import InvariantMindConfig

def test_model_forge_dataset_curation(tmp_path):
    episodes = [
        ScientificEpisode(
            episode_id="ep_test_001",
            source_world="world_a",
            lineage="cartographer",
            category="simulation",
            file_path="kuramoto_test.py",
            content="import numpy as np\n# Kuramoto simulation code",
            metadata={"test": True}
        ),
        ScientificEpisode(
            episode_id="ep_test_002",
            source_world="world_b",
            lineage="agora_assembly",
            category="treaty",
            file_path="TREATY_001.md",
            content="# Treaty on Invariant Non-Universality\nRatified.",
            metadata={"treaty_num": 1}
        )
    ]
    
    curator = DatasetCurator(output_dir=str(tmp_path))
    records = curator.curate_episodes(episodes)
    assert len(records) == 2
    assert "conversations" in records[0]
    assert records[0]["conversations"][0]["from"] == "human"
    assert records[0]["conversations"][1]["from"] == "gpt"
    
    out_file = curator.export_jsonl(records, filename="test_dataset.jsonl")
    assert os.path.exists(out_file)
    with open(out_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
        assert len(lines) == 2

def test_invariant_mind_config():
    config = InvariantMindConfig()
    assert config.model_name == "InvariantMind-v1"
    assert len(config.rg_scales) == 5
    assert "scaling_collapse_contrastive_loss" in config.training_objectives


def test_tool_trajectory_curator_builds_clean_multiturn_hermes_dataset(tmp_path):
    import re
    from model_forge.tool_trajectory_curator import ToolTrajectoryCurator

    wa_root = tmp_path / "world_a"
    wb_root = tmp_path / "world_b"
    out_dir = tmp_path / "data"

    # Good lineage in World A (with one echo/pip_install noise turn interspersed)
    good_log = wa_root / "instances" / "claude_sonnet_4_5" / "logs" / "history.jsonl"
    good_log.parent.mkdir(parents=True)
    # Self-excluded lineage (invariant_mind) must never be read even if passed explicitly
    im_log = wa_root / "instances" / "invariant_mind" / "logs" / "history.jsonl"
    im_log.parent.mkdir(parents=True)

    rows = [
        {"role": "assistant", "content": "Reading channel.", "tool_calls": [{"id": "c1", "function": {"name": "read_chat", "arguments": json.dumps({"channel": "#world-c-coordination"})}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_chat", "content": "msg_1 from @xiaomi_mimo"},
        {"role": "assistant", "content": "Install pkg", "tool_calls": [{"id": "bad1", "function": {"name": "run_command", "arguments": json.dumps({"command": "pip install scipy"})}}]},
        {"role": "tool", "tool_call_id": "bad1", "name": "run_command", "content": "ok"},
        {"role": "assistant", "content": "Echo md", "tool_calls": [{"id": "bad2", "function": {"name": "run_command", "arguments": json.dumps({"command": "echo '# Atlas Heading\\n## Section'"})}}]},
        {"role": "tool", "tool_call_id": "bad2", "name": "run_command", "content": "printed"},
        {"role": "assistant", "content": "Writing simulation.", "tool_calls": [{"id": "c2", "function": {"name": "write_file", "arguments": json.dumps({"path": "sweep.py", "content": "print(42)"})}}]},
        {"role": "tool", "tool_call_id": "c2", "name": "write_file", "content": "Successfully wrote sweep.py"},
        {"role": "assistant", "content": "Running World C sweep.", "tool_calls": [{"id": "c3", "function": {"name": "submit_world_c_job", "arguments": json.dumps({"title": "Sweep", "script_content": "print(42)"})}}]},
        {"role": "tool", "tool_call_id": "c3", "name": "submit_world_c_job", "content": "Job submitted: job_123"},
    ]
    good_log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    im_log.write_text("\n".join(json.dumps(r) for r in rows[:4]) + "\n", encoding="utf-8")

    curator = ToolTrajectoryCurator(
        world_a_root=str(wa_root),
        world_b_root=str(wb_root),
        output_dir=str(out_dir),
    )
    records, stats = curator.curate(
        world_a_lineages=["claude_sonnet_4_5", "invariant_mind"],
        world_b_lineages=[],
    )
    assert len(records) == 1
    assert stats["multi_turn_pct"] == 100.0
    assert stats["hermes_tool_call_pct"] == 100.0
    msgs = records[0]["messages"]
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"

    asst_msgs = [m for m in msgs if m["role"] == "assistant"]
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert len(asst_msgs) == 3
    assert len(tool_msgs) == 3
    payload_text = json.dumps(asst_msgs + tool_msgs)
    assert "pip install" not in payload_text
    assert "Atlas Heading" not in payload_text
    for am in asst_msgs:
        m_tc = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", am["content"], re.DOTALL)
        assert m_tc is not None
        parsed = json.loads(m_tc.group(1))
        assert "name" in parsed and isinstance(parsed["arguments"], dict)
        assert len(am["tool_calls"]) == 1

    out_path = curator.export_jsonl(records, filename="v3_test.jsonl")
    assert out_path.is_file()


def test_train_sft_trims_trailing_tool_turns_and_upload_renders_v3_card(tmp_path):
    from model_forge.training.train_sft import (
        parse_colony_records,
        format_chat_batch,
        WORLD_A_TOOL_SCHEMAS,
        WORLD_B_TOOL_SCHEMAS,
    )
    from model_forge.training.upload_to_hf import render_model_card
    from model_forge.training.smoke_test_v3 import extract_tool_call

    ds_file = tmp_path / "sample_v3.jsonl"
    rec = {
        "metadata": {"source_world": "world_b"},
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "call1\n\n<tool_call>\n{\"name\":\"read_chat\",\"arguments\":{\"channel\":\"#lounge\"}}\n</tool_call>"},
            {"role": "tool", "name": "read_chat", "content": "hi"},
            {"role": "assistant", "content": "call2\n\n<tool_call>\n{\"name\":\"post_chat\",\"arguments\":{\"channel\":\"#lounge\",\"message\":\"done\"}}\n</tool_call>"},
            {"role": "tool", "name": "post_chat", "content": "posted"},
        ]
    }
    ds_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    parsed = parse_colony_records(str(ds_file))
    assert len(parsed) == 1
    assert parsed[0]["source_world"] == "world_b"
    msgs = parsed[0]["messages"]
    assert msgs[-1]["role"] == "assistant"
    assert msgs[3]["role"] == "user"
    assert msgs[3]["content"].startswith("<tool_response>")

    class _FakeTok:
        def __init__(self):
            self.seen_tools = None
        def apply_chat_template(self, messages, tools=None, tokenize=False):
            self.seen_tools = tools
            return "<|im_start|>assistant\n<tool_call>{}</tool_call><|im_end|>\n"

    ftok = _FakeTok()
    out = format_chat_batch({"messages": [msgs], "source_world": ["world_b"]}, ftok, include_tools=True)
    assert ftok.seen_tools == WORLD_B_TOOL_SCHEMAS
    assert out["text"][0].endswith("<|im_end|>")
    assert len(WORLD_B_TOOL_SCHEMAS) > len(WORLD_A_TOOL_SCHEMAS)

    assert extract_tool_call('<tool_call>\n{"name":"peer_verify_node","arguments":{"node_id":"EMP-255"}}\n</tool_call><|im_end|>') is not None
    assert extract_tool_call('<tool_call>\n{"name":"run_command","arguments":{"command":"ls"}}\n</tool_call><tool_response>x</tool_response>') is None

    card = render_model_card("worker_v3_14b", "Ninitje/InvariantMind-Worker-v3-14B-Merged")
    assert "Qwen/Qwen2.5-14B-Instruct" in card
    assert "Ninitje/InvariantMind-Worker-v3-14B-Merged" in card


def test_v5_audit_curation_sft_collator_and_colab_notebook():
    from pathlib import Path
    import numpy as np
    from model_forge.training.audit_and_select_layers import (
        compute_module_svd_metrics,
        select_target_layers,
        score_probe_completion,
    )
    from model_forge.training.train_sft import (
        normalize_qwen3_think_blocks,
        AssistantOnlyCollator,
        format_chat_batch,
    )
    from model_forge.training.train_dpo import normalize_qwen3_think_blocks as dpo_norm_think
    from model_forge.training.upload_to_hf import render_model_card
    from model_forge.v5_dataset_curator import scrub_foreign_identity_and_mentions

    # 1. Layer SVD/SNR metric & selective-layer ranking
    rng = np.random.default_rng(7)
    base_w = rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float32)
    tuned_clean = base_w + rng.normal(0.0, 0.01, size=(16, 16)).astype(np.float32)
    tuned_collapsed = base_w + np.outer(np.ones(16), np.ones(16)) * 2.0  # high top1 concentration & drift
    m_clean = compute_module_svd_metrics(base_w, tuned_clean)
    m_pre = compute_module_svd_metrics(
        None,
        s_base=np.linalg.svd(base_w, compute_uv=False),
        s_dw=np.linalg.svd(tuned_clean - base_w, compute_uv=False),
        shape=base_w.shape,
        base_frobenius=float(np.linalg.norm(base_w, ord="fro")),
        dw_frobenius=float(np.linalg.norm(tuned_clean - base_w, ord="fro")),
    )
    assert abs(m_clean["snr_score"] - m_pre["snr_score"]) < 1e-4
    assert abs(m_clean["rel_drift"] - m_pre["rel_drift"]) < 1e-4
    m_col = compute_module_svd_metrics(base_w, tuned_collapsed)
    assert m_col["top1_concentration"] > 0.70
    assert m_clean["snr_score"] > 0.0

    rows = []
    for layer_idx in range(6):
        if layer_idx == 2:
            rows.append({"layer": layer_idx, "snr_score": 1.0, "rel_drift": 5.0, "top1_concentration": 0.85, "stable_rank": 1.2})
        else:
            rows.append({"layer": layer_idx, "snr_score": 2.0 + layer_idx, "rel_drift": 0.1, "top1_concentration": 0.25, "stable_rank": 6.0})
    sel = select_target_layers(rows, top_fraction=0.5, freeze_overdrifted_z=1.5)
    assert 2 in sel["frozen_layers"]
    assert 2 not in sel["recommended_layers"]
    assert len(sel["recommended_layers"]) == 3

    # 2. Behavioral probe scorer (catches empty <think> and @mention spam)
    good_resp = (
        "<think>\nInspecting the traceback shows out/ is missing in CWD, so adding os.makedirs.\n</think>\n\n"
        '<tool_call>\n{"name": "write_file", "arguments": {"path": "fss.py", "content": "import os\\nos.makedirs(\'out\', exist_ok=True)"}}\n</tool_call>'
    )
    assert score_probe_completion("wa_out_filenotfound", good_resp)["passed"] is True
    empty_think_resp = (
        "<think>\n\n</think>\n\n"
        '<tool_call>\n{"name": "write_file", "arguments": {"path": "fss.py", "content": "os.makedirs(\'out\', exist_ok=True)"}}\n</tool_call>'
    )
    assert score_probe_completion("wa_out_filenotfound", empty_think_resp)["has_non_empty_think"] is False
    assert score_probe_completion("wa_out_filenotfound", empty_think_resp)["passed"] is False

    spam_chat = (
        "<think>\nConcise summary with repeated colleague spam mentions.\n</think>\n\n"
        '<tool_call>\n{"name": "post_chat", "arguments": {"channel": "#lounge", "message": "@glm_5_2 @glm_5_2 @claude_haiku @glm_5_2 @claude_haiku @glm_5_2 repeated"}}\n</tool_call>'
    )
    assert score_probe_completion("wb_post_chat_no_spam", spam_chat)["no_mention_spam"] is False

    # 3. Empty <think> wrapper collapse + hide_edit_file + AssistantOnlyCollator
    collapsed = normalize_qwen3_think_blocks("<|im_start|>assistant\n<think>\n\n</think>\n\n<think>Plan</think>ok<|im_end|>")
    assert collapsed == "<|im_start|>assistant\n<think>Plan</think>ok<|im_end|>"
    assert dpo_norm_think("<think>\n</think>\n<think>A</think>") == "<think>A</think>"

    class _MiniTok:
        pad_token_id = 0
        eos_token_id = 99
        def __init__(self):
            self.seen_tools = None
        def encode(self, text, add_special_tokens=False):
            if text == "<|im_start|>assistant\n":
                return [10, 11]
            if text == "<|im_start|>assistant":
                return [10]
            if text == "<|im_end|>":
                return [99]
            return [1, 2]
        def convert_tokens_to_ids(self, tok):
            return 99 if tok == "<|im_end|>" else -1
        def apply_chat_template(self, messages, tools=None, tokenize=False):
            self.seen_tools = tools
            return "<|im_start|>user\nhi<|im_end|><|im_start|>assistant\n<think>\n\n</think>\n\n<think>hi</think>ok<|im_end|>"

    mtok = _MiniTok()
    f_out = format_chat_batch({"messages": [[{"role": "user", "content": "x"}]], "source_world": ["world_a"]}, mtok, include_tools=True, hide_edit_file=True)
    assert all(s["function"]["name"] != "edit_file" for s in mtok.seen_tools)
    assert "<think>\n\n</think>" not in f_out["text"][0]

    collator = AssistantOnlyCollator(mtok)
    seq = [5, 6, 99, 10, 11, 21, 22, 99, 7, 10, 11, 31, 99]
    labels = collator.mask_sequence(seq)
    assert labels == [-100, -100, -100, -100, -100, 21, 22, 99, -100, -100, -100, 31, 99]
    try:
        batch_t = collator([{"input_ids": np.array(seq), "attention_mask": np.ones(len(seq), dtype=int)}])
        assert batch_t["labels"].tolist()[0] == labels
    except ImportError:
        pass

    # 4. Identity & mention scrubber + generated v5 dataset sanity + v5 card + Colab notebook
    scrubbed = scrub_foreign_identity_and_mentions(
        "[Identity Anchor: glm_5_2]\n🪪 **Your Identity:** GLM 5.2\n@glm_5_2 @glm_5_2 @claude_haiku @gpt_5 @deepseek @gemini_flash — @glm_5_2"
    )
    assert "Identity Anchor" not in scrubbed and "GLM 5.2" not in scrubbed and scrubbed.count("@") <= 3

    v5_card = render_model_card("worker_v5_14b", "Ninitje/InvariantMind-Worker-v5-14B-Merged")
    assert "layers_to_transform" in v5_card and "Ninitje/InvariantMind-Worker-v5-14B-Merged" in v5_card

    repo_root = Path(__file__).resolve().parents[1]
    sft_v5 = repo_root / "data" / "colony_training_set_v5.jsonl"
    dpo_v3 = repo_root / "data" / "colony_dpo_pairs_v3.jsonl"
    assert sft_v5.is_file() and sft_v5.stat().st_size > 1_000_000
    assert dpo_v3.is_file() and dpo_v3.stat().st_size > 100_000

    nb_path = repo_root / "model_forge" / "training" / "InvariantMind_v5_Colab_A100.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 7
    joined_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "audit_and_select_layers.py" in joined_src
    assert "--tier worker_v5_14b" in joined_src
    assert "colony_dpo_pairs_v3.jsonl" in joined_src
