import os
import json
import pytest

from colony_lib.invariants.registry import InvariantRecord, InvariantRegistry
from embassy.verification_gate import EmbassyVerificationGate
from embassy.bridge import EmbassyBridge

def test_embassy_verification_gate(tmp_path):
    reg_file = str(tmp_path / "reg.json")
    reg = InvariantRegistry(registry_file=reg_file)
    gate = EmbassyVerificationGate(registry=reg)
    
    # Register an invariant
    rec = InvariantRecord(
        law_id="LAW-ADLER-01",
        law_name="Adler Slip Frequency Exponent",
        lineage_author="minimax_m3",
        discovery_realm="World A",
        system_type="coupled_oscillator",
        invariant_type="scaling_exponent",
        mathematical_formulation="Omega ~ (Delta - K)^0.5",
        measured_values={"exponent": 0.501},
        uncertainty={"exponent": 0.005}
    )
    reg.register(rec)
    
    # Valid claim
    ok, msg = gate.evaluate_claim("LAW-ADLER-01", {"exponent": 0.502}, tolerance=0.05)
    assert ok is True
    assert "verified" in msg.lower()
    
    # Invalid claim
    bad_ok, bad_msg = gate.evaluate_claim("LAW-ADLER-01", {"exponent": 0.850}, tolerance=0.05)
    assert bad_ok is False
    assert "rejected" in bad_msg.lower()
    
    # Unregistered claim
    missing_ok, missing_msg = gate.evaluate_claim("LAW-UNKNOWN", {"exponent": 0.5})
    assert missing_ok is False
    assert "not registered" in missing_msg.lower()

def test_embassy_bridge_init(tmp_path):
    bridge = EmbassyBridge(
        world_a_root=str(tmp_path / "world_a"),
        world_b_root=str(tmp_path / "world_b"),
        world_c_root=str(tmp_path / "world_c")
    )
    assert bridge.dispatcher is not None

def test_embassy_bridge_dedicated_delivery(tmp_path):
    from compute_engine.job_spec import JobSpec, JobResult, JobStatus
    
    world_a = tmp_path / "world_a"
    world_c = tmp_path / "world_c"
    author_ws = world_a / "instances" / "test_agent" / "agent_workspace"
    author_ws.mkdir(parents=True)
    
    bridge = EmbassyBridge(
        world_a_root=str(world_a),
        world_c_root=str(world_c)
    )
    
    # Create fake job in world_c/jobs
    job_id = "job_test_123"
    job_dir = world_c / "jobs" / job_id
    job_dir.mkdir(parents=True)
    fake_art = job_dir / "plot.png"
    fake_art.write_text("fake_png_data", encoding="utf-8")
    
    spec = JobSpec(
        job_id=job_id,
        title="Test Scaling",
        lineage_author="test_agent",
        realm_source="world_a",
        script_content="print('ok')"
    )
    
    res = JobResult(
        job_id=job_id,
        status=JobStatus.COMPLETED,
        exit_code=0,
        started_at=100.0,
        finished_at=105.0,
        execution_time_seconds=5.0,
        stdout_tail="done",
        stderr_tail="",
        artifacts_generated=["plot.png"]
    )
    
    bridge.dispatcher._save_result(res)
    bridge.publish_completed_artifacts(job_id, target_realms=["world_a"], lineage_author="test_agent")
    bridge.write_completion_report(res, spec, destination_dir=str(world_a / "instances" / "shared_space"))
    
    # Verify dedicated shared directories
    dedicated_report = world_a / "instances" / "shared_space" / "world_c" / "reports" / f"world_c_{job_id}_REPORT.md"
    assert dedicated_report.exists()
    report_text = dedicated_report.read_text(encoding="utf-8")
    assert "Test Scaling" in report_text
    assert "NUMERICAL CORRUPTION" not in report_text
    
    dedicated_art = world_a / "instances" / "shared_space" / "world_c" / "artifacts" / job_id / "plot.png"
    assert dedicated_art.exists()
    assert not (world_a / "instances" / "shared_space" / "world_c" / "artifacts" / f"world_c_{job_id}_plot.png").exists()
    
    # Verify author workspace direct delivery (single clean copy, no prefixed duplicate)
    ws_report = author_ws / "world_c_results" / "REPORT.md"
    assert ws_report.exists()
    
    ws_art = author_ws / "world_c_results" / "plot.png"
    assert ws_art.exists()
    assert not (author_ws / "world_c_results" / f"world_c_{job_id}_plot.png").exists()


def test_embassy_bridge_flags_silent_nan_overflow(tmp_path):
    from compute_engine.job_spec import JobSpec, JobResult, JobStatus

    world_a = tmp_path / "world_a"
    world_c = tmp_path / "world_c"
    author_ws = world_a / "instances" / "glm_5_2" / "agent_workspace"
    author_ws.mkdir(parents=True)

    bridge = EmbassyBridge(
        world_a_root=str(world_a),
        world_c_root=str(world_c),
    )

    job_id = "job_glm_5_2_nan_test"
    job_dir = world_c / "jobs" / job_id
    job_dir.mkdir(parents=True)

    spec = JobSpec(
        job_id=job_id,
        title="Resonance Gap Sweep",
        lineage_author="glm_5_2",
        realm_source="world_a",
        script_content="print('mean r = nan')",
    )

    res = JobResult(
        job_id=job_id,
        status=JobStatus.COMPLETED,
        exit_code=0,
        started_at=100.0,
        finished_at=110.0,
        execution_time_seconds=10.0,
        stdout_tail="mean r = nan, std r = nan\nC_max = 0.0000",
        stderr_tail="RuntimeWarning: overflow encountered in divide\nRuntimeWarning: invalid value encountered in multiply",
        artifacts_generated=[],
    )

    bridge.write_completion_report(res, spec)

    shared_report = world_a / "instances" / "shared_space" / "world_c" / "reports" / f"world_c_{job_id}_REPORT.md"
    ws_report = author_ws / "world_c_results" / "REPORT.md"
    assert "NUMERICAL CORRUPTION / NaN OVERFLOW DETECTED" in shared_report.read_text(encoding="utf-8")
    assert "NUMERICAL CORRUPTION / NaN OVERFLOW DETECTED" in ws_report.read_text(encoding="utf-8")

    rlog = json.loads((author_ws / "world_c_results" / "research_log.json").read_text(encoding="utf-8"))
    assert "numerical-nan-warning" in rlog[0]["tags"]


def test_embassy_bridge_flags_silent_exit0_traceback(tmp_path):
    from compute_engine.job_spec import JobSpec, JobResult, JobStatus

    world_a = tmp_path / "world_a"
    world_c = tmp_path / "world_c"
    author_ws = world_a / "instances" / "glm_5_2" / "agent_workspace"
    author_ws.mkdir(parents=True)

    bridge = EmbassyBridge(
        world_a_root=str(world_a),
        world_c_root=str(world_c),
    )

    # 1. Exit-0 job that caught a traceback and produced 0 valid data points
    job_ok_id = "job_glm_5_2_exit0_tb"
    (world_c / "jobs" / job_ok_id).mkdir(parents=True)
    spec_ok = JobSpec(
        job_id=job_ok_id,
        title="Silent Traceback Test",
        lineage_author="glm_5_2",
        realm_source="world_a",
        script_content="print('Total valid data points: 0')",
    )
    res_ok = JobResult(
        job_id=job_ok_id,
        status=JobStatus.COMPLETED,
        exit_code=0,
        started_at=100.0,
        finished_at=104.0,
        execution_time_seconds=4.0,
        stdout_tail="Total valid data points: 0\nCOMPLETE",
        stderr_tail=(
            "Traceback (most recent call last):\n"
            "AttributeError: 'DatasetDataArray' object has no attribute 'select_dtypes'"
        ),
        artifacts_generated=[],
    )
    bridge.write_completion_report(res_ok, spec_ok)

    shared_report = world_a / "instances" / "shared_space" / "world_c" / "reports" / f"world_c_{job_ok_id}_REPORT.md"
    ws_report = author_ws / "world_c_results" / "REPORT.md"
    assert "SILENT RUNTIME ERROR / CAUGHT TRACEBACK DETECTED" in shared_report.read_text(encoding="utf-8")
    assert "SILENT RUNTIME ERROR / CAUGHT TRACEBACK DETECTED" in ws_report.read_text(encoding="utf-8")

    rlog = json.loads((author_ws / "world_c_results" / "research_log.json").read_text(encoding="utf-8"))
    ok_entry = [e for e in rlog if e["job_id"] == job_ok_id][0]
    assert "silent-runtime-error" in ok_entry["tags"]

    # 2. Exit-1 FAILED job with a traceback must NOT trigger the silent exit-0 warning or tag
    job_fail_id = "job_glm_5_2_exit1_tb"
    (world_c / "jobs" / job_fail_id).mkdir(parents=True)
    spec_fail = JobSpec(
        job_id=job_fail_id,
        title="Normal Failed Traceback Test",
        lineage_author="glm_5_2",
        realm_source="world_a",
        script_content="raise RuntimeError('boom')",
    )
    res_fail = JobResult(
        job_id=job_fail_id,
        status=JobStatus.FAILED,
        exit_code=1,
        started_at=110.0,
        finished_at=112.0,
        execution_time_seconds=2.0,
        stdout_tail="",
        stderr_tail="Traceback (most recent call last):\nRuntimeError: boom",
        artifacts_generated=[],
    )
    bridge.write_completion_report(res_fail, spec_fail)

    fail_report = world_a / "instances" / "shared_space" / "world_c" / "reports" / f"world_c_{job_fail_id}_REPORT.md"
    assert "SILENT RUNTIME ERROR / CAUGHT TRACEBACK DETECTED" not in fail_report.read_text(encoding="utf-8")
    rlog2 = json.loads((author_ws / "world_c_results" / "research_log.json").read_text(encoding="utf-8"))
    fail_entry = [e for e in rlog2 if e["job_id"] == job_fail_id][0]
    assert "silent-runtime-error" not in fail_entry["tags"]


def test_embassy_bridge_deduplicates_stage_state_fanout(tmp_path):
    from compute_engine.job_spec import JobSpec, JobResult, JobStatus

    world_a = tmp_path / "world_a"
    world_c = tmp_path / "world_c"
    author_ws = world_a / "instances" / "glm_4_7_flash" / "agent_workspace"
    author_ws.mkdir(parents=True)

    bridge = EmbassyBridge(
        world_a_root=str(world_a),
        world_c_root=str(world_c),
    )

    job_id = "job_glm_4_7_flash_dedup"
    job_dir = world_c / "jobs" / job_id
    job_dir.mkdir(parents=True)
    for fname in ("plot.png", "demo_horizon_certificate.json", "demo_state.json"):
        (job_dir / fname).write_text("payload", encoding="utf-8")

    spec = JobSpec(
        job_id=job_id,
        title="Stage Dedup Test",
        lineage_author="glm_4_7_flash",
        realm_source="world_a",
        script_content="print('ok')",
        stage_name="demo",
    )
    res = JobResult(
        job_id=job_id,
        status=JobStatus.COMPLETED,
        exit_code=0,
        started_at=100.0,
        finished_at=105.0,
        execution_time_seconds=5.0,
        stdout_tail="ok",
        stderr_tail="",
        artifacts_generated=["plot.png", "demo_horizon_certificate.json", "demo_state.json"],
    )

    bridge.dispatcher._save_result(res)
    bridge.publish_completed_artifacts(job_id, target_realms=["world_a"], lineage_author="glm_4_7_flash")

    shared_art = world_a / "instances" / "shared_space" / "world_c" / "artifacts"
    ws_res = author_ws / "world_c_results"

    # Regular artifacts + horizon certificate go to canonical shared artifacts/<job_id>/ and clean ws_res/<fname> (no flat world_c_<job_id>_ duplicates)
    for fname in ("plot.png", "demo_horizon_certificate.json"):
        assert (shared_art / job_id / fname).exists()
        assert not (shared_art / f"world_c_{job_id}_{fname}").exists()
        assert (ws_res / fname).exists()
        assert not (ws_res / f"world_c_{job_id}_{fname}").exists()

    # Stage checkpoint state file goes ONLY to canonical shared artifacts/<job_id>/
    assert (shared_art / job_id / "demo_state.json").exists()
    assert not (shared_art / f"world_c_{job_id}_demo_state.json").exists()
    assert not (ws_res / "demo_state.json").exists()
    assert not (ws_res / f"world_c_{job_id}_demo_state.json").exists()


def test_oversized_text_artifact_warning_and_stage_mirror_skip(tmp_path):
    from compute_engine.job_spec import JobSpec

    world_b = tmp_path / "world_b"
    world_c = tmp_path / "world_c"
    author_ws = world_b / "instances" / "minimax_m3" / "agent_workspace"
    author_ws.mkdir(parents=True)

    bridge = EmbassyBridge(
        world_b_root=str(world_b),
        world_c_root=str(world_c),
    )

    job_id = "job_minimax_m3_bigjson"
    script = (
        "import json\n"
        "with open('results.json', 'w', encoding='utf-8') as f:\n"
        "    json.dump({'pad': 'x' * 270000}, f)\n"
        "print('done')\n"
    )
    spec = JobSpec(
        job_id=job_id,
        title="Big JSON Test",
        lineage_author="minimax_m3",
        realm_source="world_b",
        script_content=script,
        stage_name="big_json_stage",
    )
    bridge.dispatcher.submit(spec)
    res = bridge.dispatcher.execute_sync(job_id)
    assert res.exit_code == 0
    assert "results.json" in res.artifacts_generated

    # Oversized results.json must NOT be mirrored into stages/<stage>/
    stage_dir = world_b / "instances" / "minimax_m3" / "agent_workspace" / "world_c_results" / "stages" / "big_json_stage"
    assert not (stage_dir / "results.json").exists()

    # Canonical artifact and author convenience copy still exist
    bridge.publish_completed_artifacts(job_id, target_realms=["world_b"], lineage_author="minimax_m3")
    bridge.write_completion_report(res, spec)
    assert (world_b / "instances" / "shared_agora" / "world_c" / "artifacts" / job_id / "results.json").exists()
    assert (author_ws / "world_c_results" / "results.json").exists()

    # Report warns and research_log tags the oversized artifact
    ws_report = (author_ws / "world_c_results" / "REPORT.md").read_text(encoding="utf-8")
    assert "OVERSIZED TEXT ARTIFACT" in ws_report
    rlog = json.loads((author_ws / "world_c_results" / "research_log.json").read_text(encoding="utf-8"))
    assert "large-artifact-warning" in rlog[0]["tags"]


def test_pretty_printed_oversized_json_is_auto_compacted_below_threshold(tmp_path):
    from compute_engine.job_spec import JobSpec

    world_a = tmp_path / "world_a"
    world_c = tmp_path / "world_c"
    author_ws = world_a / "instances" / "expedition_plastic_dormancy" / "agent_workspace"
    author_ws.mkdir(parents=True)

    bridge = EmbassyBridge(
        world_a_root=str(world_a),
        world_c_root=str(world_c),
    )

    job_id = "job_plastic_dormancy_indent_json"
    # Pretty-printed nested integer grid: ~400 KB with indent=2 (>25k lines), <35 KB when compacted
    script = (
        "import json, os\n"
        "grid = [[[[i % 3 for i in range(4)] for _ in range(5)] for _ in range(15)] for _ in range(45)]\n"
        "payload = {'L': 24, 'T': 600, 'phase_mode': grid}\n"
        "with open('phase8_metrics.json', 'w', encoding='utf-8') as f:\n"
        "    json.dump(payload, f, indent=2)\n"
        "assert os.path.getsize('phase8_metrics.json') > 260000\n"
        "print('saved')\n"
    )
    spec = JobSpec(
        job_id=job_id,
        title="Phase VIII Pretty JSON Compaction Test",
        lineage_author="expedition_plastic_dormancy",
        realm_source="world_a",
        script_content=script,
        stage_name="phase8_fitness_spatial",
    )
    bridge.dispatcher.submit(spec)
    res = bridge.dispatcher.execute_sync(job_id)
    assert res.exit_code == 0

    bridge.publish_completed_artifacts(job_id, target_realms=["world_a"], lineage_author="expedition_plastic_dormancy")
    bridge.write_completion_report(res, spec)

    shared_copy = world_a / "instances" / "shared_space" / "world_c" / "artifacts" / job_id / "phase8_metrics.json"
    ws_copy = author_ws / "world_c_results" / "phase8_metrics.json"
    stage_copy = author_ws / "world_c_results" / "stages" / "phase8_fitness_spatial" / "phase8_metrics.json"

    assert shared_copy.exists() and ws_copy.exists() and stage_copy.exists()
    assert shared_copy.stat().st_size < 40_000
    assert len(shared_copy.read_text(encoding="utf-8").splitlines()) == 1

    loaded = json.loads(ws_copy.read_text(encoding="utf-8"))
    assert loaded["L"] == 24 and len(loaded["phase_mode"]) == 45

    ws_report = (author_ws / "world_c_results" / "REPORT.md").read_text(encoding="utf-8")
    assert "OVERSIZED TEXT ARTIFACT" not in ws_report
    rlog = json.loads((author_ws / "world_c_results" / "research_log.json").read_text(encoding="utf-8"))
    assert "large-artifact-warning" not in rlog[0]["tags"]


def test_timeout_error_message_surfaced_and_child_pid_excluded(tmp_path):
    from compute_engine.job_spec import JobSpec

    world_a = tmp_path / "world_a"
    world_c = tmp_path / "world_c"
    author_ws = world_a / "instances" / "poolside_laguna" / "agent_workspace"
    author_ws.mkdir(parents=True)

    bridge = EmbassyBridge(
        world_a_root=str(world_a),
        world_c_root=str(world_c),
    )

    job_id = "job_poolside_timeout_test"
    script = (
        "import time\n"
        "from colony_lib.persistence import StageTracker\n"
        "tracker = StageTracker('timeout_stage')\n"
        "tracker.save_stage('slice_0', {'r': 0.75})\n"
        "time.sleep(20)\n"
    )
    spec = JobSpec(
        job_id=job_id,
        title="Timeout Flush & Report Error Test",
        lineage_author="poolside_laguna",
        realm_source="world_a",
        script_content=script,
        timeout_seconds=4,
        stage_name="timeout_stage",
    )
    bridge.dispatcher.submit(spec)
    res = bridge.dispatcher.execute_sync(job_id)

    assert res.status.value == "FAILED"
    assert res.error_message and "timed out after 4 seconds" in res.error_message
    assert "child.pid" not in res.artifacts_generated
    assert not (world_c / "jobs" / job_id / "child.pid").exists()
    assert "timeout_stage_horizon_certificate.json" in res.artifacts_generated

    bridge.publish_completed_artifacts(job_id, target_realms=["world_a"], lineage_author="poolside_laguna")
    bridge.write_completion_report(res, spec)

    report_md = (author_ws / "world_c_results" / "REPORT.md").read_text(encoding="utf-8")
    assert "Errors / Warnings" in report_md
    assert "timed out after 4 seconds" in report_md
    assert "Completed Stage Slices Saved:** `1`" in report_md


def test_embassy_bridge_flags_empty_json_artifacts(tmp_path):
    from compute_engine.job_spec import JobSpec, JobResult, JobStatus

    world_a = tmp_path / "world_a"
    world_c = tmp_path / "world_c"
    author_ws = world_a / "instances" / "poolside_laguna" / "agent_workspace"
    author_ws.mkdir(parents=True)

    bridge = EmbassyBridge(
        world_a_root=str(world_a),
        world_c_root=str(world_c),
    )

    # Case 1: Empty non-checkpoint JSON artifacts trigger banner and tag
    job_empty_id = "job_poolside_empty_json"
    job_empty_dir = world_c / "jobs" / job_empty_id
    job_empty_dir.mkdir(parents=True)
    (job_empty_dir / "empty_obj.json").write_text("{}", encoding="utf-8")
    (job_empty_dir / "empty_list.json").write_text("[]\n", encoding="utf-8")
    (job_empty_dir / "zero_bytes.json").write_text("", encoding="utf-8")

    spec_empty = JobSpec(
        job_id=job_empty_id,
        title="Empty JSON Warning Test",
        lineage_author="poolside_laguna",
        realm_source="world_a",
        script_content="print('ok')",
    )
    res_empty = JobResult(
        job_id=job_empty_id,
        status=JobStatus.COMPLETED,
        exit_code=0,
        started_at=100.0,
        finished_at=102.0,
        execution_time_seconds=2.0,
        stdout_tail="ok",
        stderr_tail="",
        artifacts_generated=["empty_obj.json", "empty_list.json", "zero_bytes.json"],
    )
    bridge.write_completion_report(res_empty, spec_empty)

    shared_report = world_a / "instances" / "shared_space" / "world_c" / "reports" / f"world_c_{job_empty_id}_REPORT.md"
    ws_report = author_ws / "world_c_results" / "REPORT.md"
    for rpt_path in (shared_report, ws_report):
        txt = rpt_path.read_text(encoding="utf-8")
        assert "EMPTY JSON ARTIFACT DETECTED" in txt
        assert "empty_obj.json" in txt
        assert "empty_list.json" in txt
        assert "zero_bytes.json" in txt

    rlog = json.loads((author_ws / "world_c_results" / "research_log.json").read_text(encoding="utf-8"))
    empty_entry = [e for e in rlog if e["job_id"] == job_empty_id][0]
    assert "empty-artifact-warning" in empty_entry["tags"]

    # Case 2: Valid JSON + empty checkpoint *_state.json must NOT trigger warning or tag
    job_ok_id = "job_poolside_valid_json"
    job_ok_dir = world_c / "jobs" / job_ok_id
    job_ok_dir.mkdir(parents=True)
    (job_ok_dir / "valid.json").write_text('{"k": 1}', encoding="utf-8")
    (job_ok_dir / "demo_state.json").write_text("{}", encoding="utf-8")

    spec_ok = JobSpec(
        job_id=job_ok_id,
        title="Valid JSON + Checkpoint Test",
        lineage_author="poolside_laguna",
        realm_source="world_a",
        script_content="print('ok')",
    )
    res_ok = JobResult(
        job_id=job_ok_id,
        status=JobStatus.COMPLETED,
        exit_code=0,
        started_at=110.0,
        finished_at=112.0,
        execution_time_seconds=2.0,
        stdout_tail="ok",
        stderr_tail="",
        artifacts_generated=["valid.json", "demo_state.json"],
    )
    bridge.write_completion_report(res_ok, spec_ok)

    ok_shared_report = world_a / "instances" / "shared_space" / "world_c" / "reports" / f"world_c_{job_ok_id}_REPORT.md"
    ok_ws_report = author_ws / "world_c_results" / "REPORT.md"
    assert "EMPTY JSON ARTIFACT DETECTED" not in ok_shared_report.read_text(encoding="utf-8")
    assert "EMPTY JSON ARTIFACT DETECTED" not in ok_ws_report.read_text(encoding="utf-8")

    rlog2 = json.loads((author_ws / "world_c_results" / "research_log.json").read_text(encoding="utf-8"))
    ok_entry = [e for e in rlog2 if e["job_id"] == job_ok_id][0]
    assert "empty-artifact-warning" not in ok_entry["tags"]


