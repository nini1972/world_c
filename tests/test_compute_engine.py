import os
import json
import pytest

from compute_engine.job_spec import JobSpec, JobStatus, JobResult
from compute_engine.checkpoint import CheckpointManager
from compute_engine.dispatcher import ComputeDispatcher

def test_checkpoint_manager(tmp_path):
    cp_dir = str(tmp_path / "checkpoints")
    manager = CheckpointManager(cp_dir)
    assert not manager.exists()
    
    saved = manager.save(iteration=10, state={"val": 42.0}, force=True)
    assert saved is True
    assert manager.exists()
    
    loaded = manager.load()
    assert loaded is not None
    assert loaded["iteration"] == 10
    assert loaded["state"]["val"] == 42.0

def test_dispatcher_submission_and_execution(tmp_path):
    jobs_dir = str(tmp_path / "jobs")
    dispatcher = ComputeDispatcher(base_jobs_dir=jobs_dir)
    
    # Create a small script that runs in the job directory
    script_content = """
import json
with open("output.json", "w") as f:
    json.dump({"result": "success", "computed": 100}, f)
print("Simulation completed.")
"""
    # Write entrypoint script into job base dir so job can access it or relative path
    spec = JobSpec(
        title="Test Fast Run",
        lineage_author="test_agent",
        entrypoint="-c",
        arguments=[script_content],
        timeout_seconds=30
    )
    
    job_id = dispatcher.submit(spec)
    assert job_id.startswith("job_")
    
    # Execute synchronously
    result = dispatcher.execute_sync(job_id)
    assert result.status == JobStatus.COMPLETED
    assert result.exit_code == 0
    assert "Simulation completed." in result.stdout_tail
    assert "output.json" in result.artifacts_generated
    
    # Verify retrieval
    queried = dispatcher.get_result(job_id)
    assert queried is not None
    assert queried.status == JobStatus.COMPLETED


def test_job_spec_timeout_default_and_cap():
    default_spec = JobSpec(title="Default Timeout")
    assert default_spec.timeout_seconds == 1800

    capped = JobSpec(title="Too Long", timeout_seconds=3600)
    assert capped.timeout_seconds == 1800

    capped_from_dict = JobSpec.from_dict({"title": "Dict Cap", "timeout_seconds": 9999})
    assert capped_from_dict.timeout_seconds == 1800

    for invalid in ("bad", None, 0, -5):
        s = JobSpec(title="Invalid Timeout", timeout_seconds=invalid)
        assert s.timeout_seconds == 1800

    short = JobSpec(title="Short Timeout", timeout_seconds=30)
    assert short.timeout_seconds == 30


def test_dispatcher_pickling_error_guidance(tmp_path):
    jobs_dir = str(tmp_path / "jobs")
    dispatcher = ComputeDispatcher(base_jobs_dir=jobs_dir)

    script_content = """
import sys
sys.stderr.write("AttributeError: Can't pickle local object 'simulate' via _ForkingPickler.dumps\\n")
sys.exit(1)
"""
    spec = JobSpec(
        title="Pickling Failure Test",
        lineage_author="test_agent",
        script_content=script_content,
        timeout_seconds=30,
    )
    job_id = dispatcher.submit(spec)
    result = dispatcher.execute_sync(job_id)

    assert result.status == JobStatus.FAILED
    assert result.exit_code == 1
    assert result.error_message is not None
    assert "multiprocessing.Pool" in result.error_message
    assert "exec()" in result.error_message


def test_dispatcher_precreates_out_dir_and_harvests_artifact(tmp_path):
    jobs_dir = str(tmp_path / "jobs")
    dispatcher = ComputeDispatcher(base_jobs_dir=jobs_dir)

    script_content = """
with open("out/test_plot.png", "wb") as f:
    f.write(b"\\x89PNG\\r\\n\\x1a\\n")
print("Saved out/test_plot.png")
"""
    spec = JobSpec(
        title="Out Dir Precreate Test",
        lineage_author="test_agent",
        script_content=script_content,
        timeout_seconds=30,
    )
    job_id = dispatcher.submit(spec)
    result = dispatcher.execute_sync(job_id)

    assert result.status == JobStatus.COMPLETED
    assert result.exit_code == 0
    norm_arts = [a.replace("\\", "/") for a in result.artifacts_generated]
    assert "out/test_plot.png" in norm_arts


def test_dispatcher_filenotfound_error_guidance(tmp_path):
    jobs_dir = str(tmp_path / "jobs")
    dispatcher = ComputeDispatcher(base_jobs_dir=jobs_dir)

    script_content = """
with open("missing_dir/sub/data.txt", "w") as f:
    f.write("hello")
"""
    spec = JobSpec(
        title="Missing Subdir Test",
        lineage_author="test_agent",
        script_content=script_content,
        timeout_seconds=30,
    )
    job_id = dispatcher.submit(spec)
    result = dispatcher.execute_sync(job_id)

    assert result.status == JobStatus.FAILED
    assert result.exit_code != 0
    assert result.error_message is not None
    assert "FileNotFoundError" in result.error_message
    assert "missing_dir/sub/data.txt" in result.error_message
    assert "os.makedirs" in result.error_message


def test_compact_oversized_tabular_file_converts_numeric_csv(tmp_path):
    import numpy as np
    from compute_engine.dispatcher import compact_oversized_tabular_file

    csv_path = tmp_path / "dense_series.csv"
    rng = np.random.default_rng(7)
    arr = rng.normal(size=(40_000, 3))
    np.savetxt(csv_path, arr, delimiter=",")
    orig_size = csv_path.stat().st_size
    assert orig_size > 1_000_000

    out_path = compact_oversized_tabular_file(str(csv_path), threshold_bytes=500_000)
    assert out_path.endswith(".npz")
    assert not csv_path.exists()
    assert os.path.getsize(out_path) < orig_size
    with np.load(out_path) as data:
        assert np.allclose(data["data"], arr, rtol=1e-12, atol=1e-12)
