"""
On-policy production failures -> DPO pairs.

Each ``data/onpolicy_failures/*.jsonl`` file holds hand-reviewed preference pairs harvested from real
nightly runs of a fine-tuned lineage (e.g. InvariantMind in World A): ``rejected`` is the model's
verbatim turn, ``chosen`` is the corrected turn. Curators append these to the DPO set so the next
fine-tune is trained directly against the failure modes observed in production.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "onpolicy_failures"
REQUIRED_KEYS = ("prompt", "chosen", "rejected")


def load_onpolicy_failure_pairs(
    data_dir: Optional[Path] = None,
    repeat: int = 1,
    lineage: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Loads every valid pair from ``data_dir`` (default ``world_c/data/onpolicy_failures``).
    ``repeat`` > 1 up-weights these scarce, high-signal pairs; copies get an ``[On-policy audit #k]``
    prompt prefix (the same de-duplication convention the v5 curator uses for its templates).
    Pairs whose chosen and rejected are identical or that miss a required key are skipped.
    """
    root = Path(data_dir) if data_dir else DEFAULT_DIR
    if not root.is_dir():
        return []
    base: List[Dict[str, Any]] = []
    for fp in sorted(root.glob("*.jsonl")):
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not all(isinstance(row.get(k), str) and row[k].strip() for k in REQUIRED_KEYS):
                continue
            if row["chosen"].strip() == row["rejected"].strip():
                continue
            meta = dict(row.get("metadata") or {})
            if lineage and meta.get("lineage") != lineage:
                continue
            meta.setdefault("source", "onpolicy_production_failure")
            meta["source_file"] = fp.name
            base.append({"prompt": row["prompt"], "chosen": row["chosen"], "rejected": row["rejected"], "metadata": meta})

    out: List[Dict[str, Any]] = []
    for k in range(max(1, int(repeat))):
        for row in base:
            prompt = row["prompt"] if k == 0 else f"[On-policy audit #{k}] {row['prompt']}"
            out.append({**row, "prompt": prompt, "metadata": {**row["metadata"], "copy": k}})
    return out


__all__ = ["DEFAULT_DIR", "load_onpolicy_failure_pairs"]
