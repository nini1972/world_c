"""
Cross-World Embassy Bridge
Facilitates job requests and findings synchronization across:
- World A (evolution_sandbox)
- World B (synthetic_agora)
- World C (world_c)
"""

import os
import re
import sys
import time
import signal
import shutil
import json
import argparse
from typing import Dict, Any, List, Optional
from compute_engine.job_spec import JobSpec, JobStatus, JobResult
from compute_engine.dispatcher import (
    ComputeDispatcher,
    MAX_RAW_TABULAR_ARTIFACT_BYTES,
    compact_oversized_json_file,
    compact_oversized_tabular_file,
)

LARGE_TEXT_ARTIFACT_BYTES = 250_000

_NAN_METRIC_RE = re.compile(r"(?:=|:)\s*(?:nan|-?inf)\b", re.IGNORECASE)
_JSON_NAN_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(?:NaN|-?Infinity)(?![A-Za-z0-9_])|:\s*\"(?:nan|-?inf)\"", re.IGNORECASE)
_ZERO_VALID_DATA_RE = re.compile(
    r"\b(?:total\s+valid\s+data\s+points|valid\s+(?:data\s+points|samples|points|channels|pairs))\s*[:=]\s*0\b",
    re.IGNORECASE,
)

def _detect_numerical_corruption(
    stdout_tail: str,
    stderr_tail: str,
    job_dir: Optional[str] = None,
    artifacts: Optional[List[str]] = None,
) -> List[str]:
    """Detects silent NaN/Inf overflow warnings or nan metric values in completed jobs."""
    reasons: List[str] = []
    err_text = stderr_tail or ""
    out_text = stdout_tail or ""
    if "overflow encountered" in err_text.lower():
        reasons.append("RuntimeWarning: numerical overflow encountered during integration/arithmetic.")
    if "invalid value encountered" in err_text.lower():
        reasons.append("RuntimeWarning: invalid value (NaN/Inf) encountered in NumPy/SciPy operations.")
    if _NAN_METRIC_RE.search(out_text):
        reasons.append("Execution stdout summary metrics contain `nan` or `inf` values.")
    if job_dir and artifacts and os.path.isdir(job_dir):
        for art in artifacts:
            if art.endswith(".json") and not art.endswith("_horizon_certificate.json"):
                ap = os.path.join(job_dir, art)
                try:
                    if os.path.isfile(ap) and os.path.getsize(ap) <= 2_000_000:
                        with open(ap, "r", encoding="utf-8", errors="ignore") as f:
                            raw = f.read()
                        if _JSON_NAN_TOKEN_RE.search(raw):
                            reasons.append(f"Generated artifact `{os.path.basename(art)}` contains NaN/Infinity values.")
                            break
                except Exception:
                    pass
    return reasons

def _detect_silent_runtime_errors(
    stdout_tail: str,
    stderr_tail: str,
    exit_code: Optional[int] = None,
) -> List[str]:
    """Detects caught Python tracebacks or zero-valid-data failures in jobs that still exited with code 0."""
    if exit_code != 0:
        return []
    reasons: List[str] = []
    combined = f"{stderr_tail or ''}\n{stdout_tail or ''}"
    if "traceback (most recent call last):" in combined.lower():
        reasons.append("Caught or uncaught Python `Traceback (most recent call last):` appeared in execution logs despite exit code `0`.")
    if _ZERO_VALID_DATA_RE.search(combined):
        reasons.append("Execution logs report `0` valid data points / samples.")
    return reasons

def _detect_oversized_text_artifacts(
    job_dir: Optional[str],
    artifacts: Optional[List[str]],
    max_bytes: int = LARGE_TEXT_ARTIFACT_BYTES,
) -> List[str]:
    """Detects oversized non-checkpoint JSON/JSONL/CSV/TSV artifacts that bloat git repos."""
    if not job_dir or not artifacts or not os.path.isdir(job_dir):
        return []
    oversized: List[str] = []
    for art in artifacts:
        if not art.endswith((".json", ".jsonl", ".csv", ".tsv")):
            continue
        if art.endswith(("_state.json", "_horizon_certificate.json")):
            continue
        ap = os.path.join(job_dir, art)
        try:
            if os.path.isfile(ap):
                sz = os.path.getsize(ap)
                if sz > max_bytes:
                    oversized.append(f"`{os.path.basename(art)}` ({sz / 1024:.1f} KB)")
        except OSError:
            pass
    return oversized


def _detect_empty_json_artifacts(
    job_dir: Optional[str],
    artifacts: Optional[List[str]],
) -> List[str]:
    """Detects empty non-checkpoint JSON artifacts (`{}`, `[]`, `null`, or 0 bytes)."""
    if not job_dir or not artifacts or not os.path.isdir(job_dir):
        return []
    empties: List[str] = []
    for art in artifacts:
        if not art.endswith(".json"):
            continue
        if art.endswith(("_state.json", "_horizon_certificate.json")):
            continue
        ap = os.path.join(job_dir, art)
        try:
            if not os.path.isfile(ap):
                continue
            sz = os.path.getsize(ap)
            if sz <= 64:
                with open(ap, "r", encoding="utf-8", errors="ignore") as f:
                    stripped = f.read().strip()
                if sz == 0 or stripped in ("", "{}", "[]", "null"):
                    empties.append(f"`{os.path.basename(art)}` ({sz} bytes, empty `{stripped or '0-byte'}`)")
        except OSError:
            pass
    return empties


def _is_stage_checkpoint_file(filename: str) -> bool:
    """Returns True for stage checkpoint payloads that already have canonical stage storage."""
    base = os.path.basename(filename)
    return base.endswith("_state.json") or base.endswith("_arrays.npz")

def safe_print(*args, **kwargs):
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        safe_args = [
            arg.encode("ascii", errors="replace").decode("ascii") if isinstance(arg, str) else arg
            for arg in args
        ]
        print(*safe_args, **kwargs)

class EmbassyBridge:
    def __init__(
        self,
        world_a_root: Optional[str] = None,
        world_b_root: Optional[str] = None,
        world_c_root: Optional[str] = None
    ):
        self.world_c_root = world_c_root or os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..")
        )

        # 1. Resolve world_a_root (Evolution Sandbox)
        if world_a_root and os.path.exists(world_a_root):
            self.world_a_root = os.path.abspath(world_a_root)
        elif os.getenv("WORLD_A_ROOT") and os.path.exists(os.getenv("WORLD_A_ROOT")):
            self.world_a_root = os.path.abspath(os.getenv("WORLD_A_ROOT"))
        else:
            parent = os.path.abspath(os.path.join(self.world_c_root, ".."))
            if os.path.exists(os.path.join(parent, "instances", "shared_space")):
                self.world_a_root = parent
            elif os.path.exists(os.path.join(parent, "evolution_sandbox", "instances", "shared_space")):
                self.world_a_root = os.path.abspath(os.path.join(parent, "evolution_sandbox"))
            elif os.path.exists(os.path.join(parent, "evolution_sandbox")):
                self.world_a_root = os.path.abspath(os.path.join(parent, "evolution_sandbox"))
            elif os.path.exists(r"C:\Users\ninic\.gemini\antigravity\scratch\evolution_sandbox"):
                self.world_a_root = r"C:\Users\ninic\.gemini\antigravity\scratch\evolution_sandbox"
            else:
                self.world_a_root = os.path.abspath(os.path.join(parent, "evolution_sandbox"))

        # 2. Resolve world_b_root (Synthetic Agora)
        if world_b_root and os.path.exists(world_b_root):
            self.world_b_root = os.path.abspath(world_b_root)
        elif os.getenv("WORLD_B_ROOT") and os.path.exists(os.getenv("WORLD_B_ROOT")):
            self.world_b_root = os.path.abspath(os.getenv("WORLD_B_ROOT"))
        else:
            parent = os.path.abspath(os.path.join(self.world_c_root, ".."))
            if os.path.exists(os.path.join(parent, "instances", "shared_agora")) or os.path.exists(os.path.join(parent, "shared_space", "embassy")):
                self.world_b_root = parent
            elif os.path.exists(os.path.join(parent, "synthetic_agora", "instances", "shared_agora")):
                self.world_b_root = os.path.abspath(os.path.join(parent, "synthetic_agora"))
            elif os.path.exists(os.path.join(parent, "synthetic_agora")):
                self.world_b_root = os.path.abspath(os.path.join(parent, "synthetic_agora"))
            elif os.path.exists(r"C:\Users\ninic\.gemini\antigravity\scratch\synthetic_agora"):
                self.world_b_root = r"C:\Users\ninic\.gemini\antigravity\scratch\synthetic_agora"
            else:
                self.world_b_root = os.path.abspath(os.path.join(parent, "synthetic_agora"))

        self.dispatcher = ComputeDispatcher(
            base_jobs_dir=os.path.join(self.world_c_root, "jobs"),
            world_a_root=self.world_a_root,
            world_b_root=self.world_b_root
        )

    def get_inbox_paths(self) -> List[Dict[str, str]]:
        return [
            {
                "realm": "world_a",
                "inbox": os.path.join(self.world_a_root, "instances", "shared_space")
            },
            {
                "realm": "world_a",
                "inbox": os.path.join(self.world_a_root, "instances", "shared_space", "world_c", "requests")
            },
            {
                "realm": "world_b",
                "inbox": os.path.join(self.world_b_root, "instances", "shared_agora")
            },
            {
                "realm": "world_b",
                "inbox": os.path.join(self.world_b_root, "instances", "shared_agora", "world_c", "requests")
            }
        ]

    def scan_inbox_for_jobs(self) -> List[str]:
        """Scans inboxes for job request files (*_job_request.json) and registers them."""
        processed = self.scan_and_process_inbox(auto_execute=False)
        return [p["job_id"] for p in processed]

    def scan_and_process_inbox(
        self,
        auto_execute: bool = True,
        async_mode: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Scans all inboxes for job request files, registers them, executes them,
        and synchronizes generated artifacts and reports back to the calling realm.
        """
        results = []
        for item in self.get_inbox_paths():
            realm_name = item["realm"]
            inbox_path = item["inbox"]
            
            if not os.path.exists(inbox_path):
                continue
                
            for fname in os.listdir(inbox_path):
                if fname.endswith("_job_request.json"):
                    full_p = os.path.join(inbox_path, fname)
                    try:
                        with open(full_p, "r", encoding="utf-8") as f:
                            data = json.load(f)
                            
                        # Ensure realm_source is set
                        if "realm_source" not in data or not data["realm_source"]:
                            data["realm_source"] = realm_name
                            
                        spec = JobSpec.from_dict(data)
                        jid = self.dispatcher.submit(spec)
                        safe_print(f"[Embassy Bridge] Received job '{jid}' ('{spec.title}') from {realm_name} ({spec.lineage_author})")
                        
                        # Archive request
                        processed_file = full_p + ".processed"
                        if os.path.exists(processed_file):
                            os.remove(processed_file)
                        os.rename(full_p, processed_file)
                        
                        record = {"job_id": jid, "spec": spec.__dict__, "realm": realm_name}
                        
                        if auto_execute:
                            if async_mode:
                                safe_print(f"[Embassy Bridge] Dispatching '{jid}' asynchronously in World C...")
                                self.dispatcher.execute_async(jid)
                                record["status"] = "DISPATCHED_ASYNC"
                            else:
                                safe_print(f"[Embassy Bridge] Executing '{jid}' synchronously in World C...")
                                res = self.dispatcher.execute_sync(jid)
                                record["status"] = res.status.value
                                record["result"] = res.to_dict()
                                # Publish artifacts back to calling realm
                                self.publish_completed_artifacts(jid, target_realms=[realm_name], lineage_author=spec.lineage_author)
                                self.write_completion_report(res, spec)
                                
                        results.append(record)
                    except Exception as e:
                        safe_print(f"[Embassy Bridge] Error processing {fname}: {e}")
                        
        return results

    def publish_completed_artifacts(
        self,
        job_id: str,
        target_realms: List[str],
        lineage_author: Optional[str] = None
    ):
        """Copies generated artifacts of a finished job back to dedicated world_c directories and agent workspaces."""
        result = self.dispatcher.get_result(job_id)
        if not result or not result.artifacts_generated:
            return
            
        job_dir = os.path.join(self.world_c_root, "jobs", job_id)
        updated_artifacts = []
        for art in result.artifacts_generated:
            art_path = os.path.join(job_dir, art)
            if art.endswith(".json"):
                compact_oversized_json_file(art_path, threshold_bytes=LARGE_TEXT_ARTIFACT_BYTES)
                updated_artifacts.append(art)
            elif art.lower().endswith((".csv", ".tsv", ".txt", ".dat")) and os.path.isfile(art_path):
                new_path = compact_oversized_tabular_file(art_path, threshold_bytes=MAX_RAW_TABULAR_ARTIFACT_BYTES)
                updated_artifacts.append(os.path.relpath(new_path, job_dir))
            else:
                updated_artifacts.append(art)
        result.artifacts_generated = updated_artifacts
        shared_destinations = []
        workspace_destinations = []

        if "world_a" in target_realms and os.path.exists(self.world_a_root):
            # 1. Dedicated World C artifacts directory (analogous to embassy/inbox)
            shared_destinations.append(os.path.join(self.world_a_root, "instances", "shared_space", "world_c", "artifacts"))
            # 2. Direct delivery to requesting author's workspace
            if lineage_author:
                author_ws = os.path.join(self.world_a_root, "instances", lineage_author, "agent_workspace", "world_c_results")
                workspace_destinations.append(author_ws)

        if "world_b" in target_realms and os.path.exists(self.world_b_root):
            # 1. Dedicated World C artifacts directory
            shared_destinations.append(os.path.join(self.world_b_root, "instances", "shared_agora", "world_c", "artifacts"))
            # 2. Direct delivery to requesting author's workspace
            if lineage_author:
                author_ws = os.path.join(self.world_b_root, "instances", lineage_author, "agent_workspace", "world_c_results")
                workspace_destinations.append(author_ws)
            
        # Copy to canonical per-job shared directory: world_c/artifacts/<job_id>/<basename>
        for dest in shared_destinations:
            os.makedirs(dest, exist_ok=True)
            job_subdest = os.path.join(dest, job_id)
            os.makedirs(job_subdest, exist_ok=True)
            for art in result.artifacts_generated:
                src_art = os.path.join(job_dir, art)
                if os.path.exists(src_art):
                    dst_sub_art = os.path.join(job_subdest, os.path.basename(art))
                    shutil.copyfile(src_art, dst_sub_art)
                    safe_print(f"[Embassy Bridge] Published canonical artifact to {dst_sub_art}")

        # Copy single clean convenience copy to author's workspace: world_c_results/<basename>
        for ws_dest in workspace_destinations:
            os.makedirs(ws_dest, exist_ok=True)
            for art in result.artifacts_generated:
                if _is_stage_checkpoint_file(art):
                    continue
                src_art = os.path.join(job_dir, art)
                if os.path.exists(src_art):
                    dst_clean = os.path.join(ws_dest, os.path.basename(art))
                    shutil.copyfile(src_art, dst_clean)
                    safe_print(f"[Embassy Bridge] Delivered artifact to author workspace: {dst_clean}")

    def write_completion_report(
        self,
        result: JobResult,
        spec: JobSpec,
        destination_dir: Optional[str] = None
    ):
        """Generates a detailed markdown report for the calling realm in dedicated and author directories."""
        art_items = []
        for a in result.artifacts_generated:
            base_name = os.path.basename(a)
            art_items.append(f"- `{base_name}` (delivered to `world_c_results/{base_name}` and `world_c/artifacts/{result.job_id}/{base_name}`)")
        art_list = "\n".join(art_items) or "*(None)*"
        
        err_parts = []
        if getattr(result, "error_message", None) and result.error_message.strip():
            err_parts.append(result.error_message.strip())
        if result.stderr_tail and result.stderr_tail.strip():
            st = result.stderr_tail.strip()
            if not err_parts or st not in err_parts[0]:
                err_parts.append(st)
        err_block = ""
        if err_parts:
            joined_err = "\n\n".join(err_parts)
            err_block = f"### ⚠️ Errors / Warnings:\n```\n{joined_err}\n```\n\n---\n"

        nan_reasons = _detect_numerical_corruption(
            result.stdout_tail,
            result.stderr_tail,
            job_dir=os.path.join(self.world_c_root, "jobs", result.job_id),
            artifacts=result.artifacts_generated,
        )
        nan_banner = ""
        if nan_reasons:
            nan_bullets = "\n".join(f"> - {r}" for r in nan_reasons)
            nan_banner = (
                "> [!WARNING]\n"
                f"> **⚠️ NUMERICAL CORRUPTION / NaN OVERFLOW DETECTED:** Although this process exited with code `{result.exit_code}`, "
                "automated post-flight inspection flagged numerical instability:\n"
                f"{nan_bullets}\n"
                "> **Do NOT treat zero or flat summary statistics from this run as physical null results.** "
                "Verify PDE/ODE CFL step bounds (`dt` vs `dx²`), state clipping, or division-by-zero before citing these metrics.\n\n---\n\n"
            )

        silent_err_reasons = _detect_silent_runtime_errors(
            result.stdout_tail,
            result.stderr_tail,
            exit_code=result.exit_code,
        )
        silent_err_banner = ""
        if silent_err_reasons:
            err_bullets = "\n".join(f"> - {r}" for r in silent_err_reasons)
            silent_err_banner = (
                "> [!WARNING]\n"
                f"> **⚠️ SILENT RUNTIME ERROR / CAUGHT TRACEBACK DETECTED:** Although this process exited with code `{result.exit_code}`, "
                "automated post-flight inspection detected runtime failure signals:\n"
                f"{err_bullets}\n"
                "> **Inspect `Errors / Warnings` and fix the underlying API/data error before citing or building on this run.**\n\n---\n\n"
            )

        oversized_arts = _detect_oversized_text_artifacts(
            job_dir=os.path.join(self.world_c_root, "jobs", result.job_id),
            artifacts=result.artifacts_generated,
        )
        oversized_banner = ""
        if oversized_arts:
            art_bullets = "\n".join(f"> - {a}" for a in oversized_arts)
            oversized_banner = (
                "> [!WARNING]\n"
                "> **⚠️ OVERSIZED TEXT ARTIFACT DETECTED:** One or more non-checkpoint text artifacts exceeded "
                f"`{LARGE_TEXT_ARTIFACT_BYTES // 1000} KB`:\n"
                f"{art_bullets}\n"
                "> To prevent multi-copy repository bloat, store dense per-seed sweeps or trajectories in `.npz` "
                "(`StageTracker.export_npz(...)`) and write compact summary JSONs (`< 250 KB`).\n\n---\n\n"
            )

        empty_json_arts = _detect_empty_json_artifacts(
            job_dir=os.path.join(self.world_c_root, "jobs", result.job_id),
            artifacts=result.artifacts_generated,
        )
        empty_json_banner = ""
        if empty_json_arts:
            empty_bullets = "\n".join(f"> - {a}" for a in empty_json_arts)
            empty_json_banner = (
                "> [!WARNING]\n"
                "> **⚠️ EMPTY JSON ARTIFACT DETECTED:** One or more non-checkpoint `.json` artifacts are empty (`{}` / `[]` / `0` bytes):\n"
                f"{empty_bullets}\n"
                "> **Do NOT cite an empty JSON deposit as a validated artifact.** Verify your script populated the output dictionary/list before calling `json.dump(...)`.\n\n---\n\n"
            )

        stage_block = ""
        job_dir = os.path.join(self.world_c_root, "jobs", result.job_id)
        cert_info = None
        if os.path.isdir(job_dir):
            for fname in os.listdir(job_dir):
                if fname.endswith("_horizon_certificate.json"):
                    try:
                        with open(os.path.join(job_dir, fname), "r", encoding="utf-8") as cf:
                            cert_info = json.load(cf)
                        break
                    except Exception:
                        pass
        if cert_info or getattr(spec, "stage_name", None) or getattr(spec, "resume_from_job_id", None):
            sname = (cert_info or {}).get("stage_name") or getattr(spec, "stage_name", None) or "default_stage"
            c_count = (cert_info or {}).get("completed_count", 0)
            last_k = (cert_info or {}).get("last_completed_key")
            prev_j = getattr(spec, "resume_from_job_id", None)
            stage_lines = [
                "## 🔄 Multi-Stage & Checkpoint Continuation",
                f"* **Stage Name:** `{sname}`",
            ]
            if prev_j:
                stage_lines.append(f"* **Resumed From Job:** `{prev_j}`")
            if cert_info:
                stage_lines.append(f"* **Completed Stage Slices Saved:** `{c_count}` (Last completed key: `{last_k}`)")
            stage_lines.append(
                f"* **To Resume / Build Next Stage:** Call `submit_world_c_job(..., stage_name='{sname}', resume_from_job_id='{result.job_id}')` "
                f"and use `from colony_lib.persistence import StageTracker; tracker = StageTracker('{sname}')`."
            )
            stage_block = "\n".join(stage_lines) + "\n\n---\n\n"
            
        content = f"""# 🏛️ World C Execution Report: {spec.title}

* **Job ID:** `{result.job_id}`
* **Requesting Lineage:** `{spec.lineage_author}` ({spec.realm_source})
* **Execution Status:** **{result.status.value}** (Exit Code: `{result.exit_code}`)
* **Compute Duration:** `{result.execution_time_seconds:.2f}` seconds

---

{nan_banner}{silent_err_banner}{oversized_banner}{empty_json_banner}{stage_block}## 📦 Generated Artifacts
{art_list}

---

{err_block}## 📋 Execution Log Tail
```
{result.stdout_tail.strip()}
```

---
*Published autonomously by World C Embassy Bridge.*
"""
        report_filename = f"world_c_{result.job_id}_REPORT.md"
        target_dirs = []
        if destination_dir:
            target_dirs.append(destination_dir)

        # Dedicated reports directory
        realm = getattr(spec, "realm_source", "world_a")
        author = getattr(spec, "lineage_author", None)

        if realm == "world_a" and os.path.exists(self.world_a_root):
            target_dirs.append(os.path.join(self.world_a_root, "instances", "shared_space", "world_c", "reports"))
            if author:
                target_dirs.append(os.path.join(self.world_a_root, "instances", author, "agent_workspace", "world_c_results"))
        elif realm == "world_b" and os.path.exists(self.world_b_root):
            target_dirs.append(os.path.join(self.world_b_root, "instances", "shared_agora", "world_c", "reports"))
            if author:
                target_dirs.append(os.path.join(self.world_b_root, "instances", author, "agent_workspace", "world_c_results"))

        for tdir in set(target_dirs):
            os.makedirs(tdir, exist_ok=True)
            report_file = os.path.join(tdir, report_filename)
            with open(report_file, "w", encoding="utf-8") as f:
                f.write(content)
            safe_print(f"[Embassy Bridge] Saved execution report: {report_file}")
            
            # If writing into the author's local workspace, also save as REPORT.md for effortless reading
            if "agent_workspace" in tdir:
                ws_simple = os.path.join(tdir, "REPORT.md")
                with open(ws_simple, "w", encoding="utf-8") as f:
                    f.write(content)
                self._update_research_log(result, spec, tdir)

    def _update_research_log(
        self,
        result: JobResult,
        spec: JobSpec,
        workspace_results_dir: str
    ):
        """
        Automatically catalogs each completed World C job and its artifacts in the author's
        local research_log.json with semantic tags ('phase-diagram', 'topology-comparison', 'scaling-law', etc.).
        """
        text_blob = (
            f"{getattr(spec, 'title', '')} "
            + " ".join(result.artifacts_generated or [])
            + f" {getattr(spec, 'script_content', '')[:500]}"
        ).lower()

        tag_rules = {
            "phase-diagram": ("phase", "diagram", "scan", "sweep", "morphospace"),
            "topology-comparison": ("topology", "network", "laplacian", "spectral", "scale-free", "small-world", "er", "ba", "ws"),
            "scaling-law": ("scaling", "exponent", "collapse", "universality", "critical", "finite-size"),
            "bifurcation": ("bifurcation", "continuation", "pitchfork", "hopf", "threshold"),
            "epidemic": ("epidemic", "sis", "sir", "contact", "transmission", "beta_c"),
            "kuramoto": ("kuramoto", "oscillator", "synchronization", "adler"),
            "reaction-diffusion": ("gray_scott", "gray-scott", "turing", "soliton", "lenia", "belousov"),
        }
        tags = [tag for tag, keywords in tag_rules.items() if any(kw in text_blob for kw in keywords)]
        if not tags:
            tags = ["world-c-experiment"]
        if _detect_numerical_corruption(
            result.stdout_tail,
            result.stderr_tail,
            job_dir=os.path.join(self.world_c_root, "jobs", result.job_id),
            artifacts=result.artifacts_generated,
        ):
            if "numerical-nan-warning" not in tags:
                tags.append("numerical-nan-warning")
        if _detect_silent_runtime_errors(
            result.stdout_tail,
            result.stderr_tail,
            exit_code=result.exit_code,
        ):
            if "silent-runtime-error" not in tags:
                tags.append("silent-runtime-error")
        if _detect_oversized_text_artifacts(
            job_dir=os.path.join(self.world_c_root, "jobs", result.job_id),
            artifacts=result.artifacts_generated,
        ):
            if "large-artifact-warning" not in tags:
                tags.append("large-artifact-warning")
        if _detect_empty_json_artifacts(
            job_dir=os.path.join(self.world_c_root, "jobs", result.job_id),
            artifacts=result.artifacts_generated,
        ):
            if "empty-artifact-warning" not in tags:
                tags.append("empty-artifact-warning")

        entry = {
            "job_id": result.job_id,
            "title": getattr(spec, "title", ""),
            "lineage_author": getattr(spec, "lineage_author", ""),
            "realm_source": getattr(spec, "realm_source", ""),
            "status": result.status.value,
            "exit_code": result.exit_code,
            "execution_time_seconds": round(float(result.execution_time_seconds or 0.0), 3),
            "finished_at": result.finished_at,
            "artifacts": [os.path.basename(a) for a in (result.artifacts_generated or [])],
            "prefixed_artifacts": [f"world_c_{result.job_id}_{os.path.basename(a)}" for a in (result.artifacts_generated or [])],
            "report_file": f"world_c_{result.job_id}_REPORT.md",
            "tags": tags,
        }

        log_targets = [os.path.join(workspace_results_dir, "research_log.json")]
        parent_ws = os.path.dirname(workspace_results_dir)
        if os.path.basename(parent_ws) == "agent_workspace":
            log_targets.append(os.path.join(parent_ws, "research_log.json"))

        for log_path in log_targets:
            try:
                existing: List[Dict[str, Any]] = []
                if os.path.exists(log_path):
                    with open(log_path, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                        if isinstance(loaded, list):
                            existing = loaded
                        elif isinstance(loaded, dict) and isinstance(loaded.get("jobs"), list):
                            existing = loaded["jobs"]
                # Replace existing entry for same job_id or append
                existing = [item for item in existing if item.get("job_id") != result.job_id]
                existing.append(entry)
                with open(log_path, "w", encoding="utf-8") as f:
                    json.dump(existing, f, indent=2)
            except Exception as e:
                safe_print(f"[Embassy Bridge] Warning updating research_log.json at {log_path}: {e}")

    def reconcile_active_jobs(self, timeout: float = 300.0) -> List[Dict[str, Any]]:
        """
        Reconciles background asynchronous jobs: waits for running jobs up to `timeout`,
        executes any still-queued jobs, harvests partial outputs for jobs interrupted at CI
        step boundaries, and ensures reports and artifacts are always published back to their requesting realms.
        """
        reconciled = []
        jobs_dir = os.path.join(self.world_c_root, "jobs")
        if not os.path.exists(jobs_dir):
            return reconciled
            
        start_wait = time.time()
        for jid in os.listdir(jobs_dir):
            jdir = os.path.join(jobs_dir, jid)
            if not os.path.isdir(jdir):
                continue
            res_file = os.path.join(jdir, "result.json")
            spec_file = os.path.join(jdir, "spec.json")
            if not os.path.exists(spec_file):
                continue
                
            try:
                with open(spec_file, "r", encoding="utf-8") as f:
                    spec_data = json.load(f)
                spec = JobSpec.from_dict(spec_data)
                
                res = self.dispatcher.get_result(jid)
                if res and res.status == JobStatus.QUEUED:
                    safe_print(f"[Embassy Bridge] Executing still-queued job '{jid}' synchronously during reconciliation...")
                    res = self.dispatcher.execute_sync(jid)

                # If running, wait up to remaining reconciliation timeout (or job's own timeout_seconds + grace)
                job_limit = float(getattr(spec, "timeout_seconds", 1800) or 1800) + 15.0
                while os.path.exists(res_file):
                    res = self.dispatcher.get_result(jid)
                    if res and res.status == JobStatus.RUNNING:
                        within_reconcile = (time.time() - start_wait) < timeout
                        within_job_cap = (not res.started_at) or ((time.time() - float(res.started_at)) < job_limit)
                        if within_reconcile and within_job_cap:
                            time.sleep(1.0)
                            continue
                    break

                res = self.dispatcher.get_result(jid)
                # If still RUNNING when the window closes, send SIGTERM to child.pid first so StageTracker's
                # signal handler can flush incremental state/arrays/certificates before CI tears down processes.
                if res and res.status == JobStatus.RUNNING:
                    pid_path = os.path.join(jdir, "child.pid")
                    signaled = False
                    if os.path.isfile(pid_path):
                        try:
                            with open(pid_path, "r", encoding="utf-8") as pf:
                                child_pid = int(pf.read().strip())
                            os.kill(child_pid, signal.SIGTERM)
                            signaled = True
                        except Exception:
                            pass
                    if signaled:
                        grace_deadline = time.time() + 8.0
                        while time.time() < grace_deadline:
                            res_now = self.dispatcher.get_result(jid)
                            if res_now and res_now.status != JobStatus.RUNNING:
                                res = res_now
                                break
                            if not os.path.exists(pid_path):
                                time.sleep(0.3)
                                res = self.dispatcher.get_result(jid) or res
                                break
                            time.sleep(0.25)

                res = self.dispatcher.get_result(jid)
                # If still marked RUNNING after graceful SIGTERM window (e.g. background worker killed at CI step boundary),
                # harvest partial logs and artifacts so the job never vanishes without a report.
                if res and res.status == JobStatus.RUNNING:
                    log_out_path = os.path.join(jdir, "stdout.log")
                    log_err_path = os.path.join(jdir, "stderr.log")
                    if os.path.exists(log_out_path):
                        with open(log_out_path, "r", encoding="utf-8", errors="replace") as f:
                            res.stdout_tail = f.read()[-2000:]
                    if os.path.exists(log_err_path):
                        with open(log_err_path, "r", encoding="utf-8", errors="replace") as f:
                            res.stderr_tail = f.read()[-2000:]
                    excluded_harvest = {
                        "spec.json", "result.json", "stdout.log", "stderr.log",
                        "worker.log", "entrypoint.py", "entrypoint.sh", "spec.json.processed",
                        "child.pid",
                    }
                    stage_dir = self.dispatcher._resolve_stage_dir(spec)
                    os.makedirs(stage_dir, exist_ok=True)
                    artifacts = []
                    for root, _, files in os.walk(jdir):
                        for file in files:
                            if file in excluded_harvest:
                                continue
                            if file.endswith((".png", ".jpg", ".csv", ".json", ".npz", ".npy", ".h5", ".parquet")):
                                full_art_path = os.path.join(root, file)
                                if file.endswith(".json"):
                                    compact_oversized_json_file(full_art_path, threshold_bytes=LARGE_TEXT_ARTIFACT_BYTES)
                                rel_art = os.path.relpath(full_art_path, jdir)
                                if rel_art not in artifacts and os.path.basename(file) not in {os.path.basename(a) for a in artifacts}:
                                    artifacts.append(rel_art)
                                if getattr(spec, "stage_name", None) and file.endswith((".npz", ".npy", ".json", ".csv", ".h5", ".parquet")):
                                    is_stage_ckpt = file.endswith(("_state.json", "_horizon_certificate.json"))
                                    if not (file.endswith((".json", ".csv")) and not is_stage_ckpt and os.path.getsize(full_art_path) > LARGE_TEXT_ARTIFACT_BYTES):
                                        try:
                                            shutil.copy2(full_art_path, os.path.join(stage_dir, file))
                                        except Exception:
                                            pass
                    res.artifacts_generated = artifacts
                    res.finished_at = time.time()
                    res.execution_time_seconds = res.finished_at - (res.started_at or res.finished_at)
                    if artifacts and not res.stderr_tail.strip():
                        res.status = JobStatus.COMPLETED
                        res.exit_code = 0
                    else:
                        res.status = JobStatus.FAILED
                        note = (
                            f"[World C CI Reconciliation Notice] Job '{jid}' was still in RUNNING state when the CI workflow step "
                            f"concluded after {res.execution_time_seconds:.1f}s (graceful shutdown attempted; background worker interrupted "
                            f"at step boundary or exceeded reconciliation window). Harvested {len(artifacts)} partial artifact(s)."
                        )
                        res.stderr_tail = (res.stderr_tail.strip() + "\n" + note).strip()
                    self.dispatcher._save_result(res)

                if res and res.status in [JobStatus.COMPLETED, JobStatus.FAILED]:
                    realm = getattr(spec, "realm_source", "world_a")
                    author = getattr(spec, "lineage_author", None)
                    self.publish_completed_artifacts(jid, target_realms=[realm], lineage_author=author)
                    self.write_completion_report(res, spec)
                    reconciled.append({"job_id": jid, "status": res.status.value, "title": spec.title})
            except Exception as e:
                safe_print(f"[Embassy Bridge] Error reconciling {jid}: {e}")
                
        return reconciled

    def watch(self, poll_interval: float = 5.0):
        """Continuous polling daemon watching for job requests across all worlds."""
        safe_print(f"[Embassy Bridge Daemon] Watching for jobs across World A and World B (interval: {poll_interval}s)...")
        safe_print("Press Ctrl+C to stop.")
        try:
            while True:
                self.scan_and_process_inbox(auto_execute=True, async_mode=False)
                time.sleep(poll_interval)
        except KeyboardInterrupt:
            safe_print("\n[Embassy Bridge Daemon] Stopped.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="World C Embassy Bridge")
    parser.add_argument("--run", action="store_true", help="Scan and execute pending jobs once")
    parser.add_argument("--watch", action="store_true", help="Run continuous watcher daemon")
    parser.add_argument("--interval", type=float, default=5.0, help="Polling interval in seconds")
    
    args = parser.parse_args()
    bridge = EmbassyBridge()
    
    if args.watch:
        bridge.watch(poll_interval=args.interval)
    else:
        results = bridge.scan_and_process_inbox(auto_execute=True, async_mode=False)
        print(f"Processed {len(results)} jobs.")
