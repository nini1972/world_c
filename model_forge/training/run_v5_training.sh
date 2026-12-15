#!/usr/bin/env bash
set -euo pipefail

# End-to-end InvariantMind-v5 (14B Selective-Layer QLoRA + On-Policy Failure DPO) pipeline.
# Recommended GPU: Google Colab A100 40GB/80GB High-RAM or RunPod L40S/A100 80GB.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}/model_forge/training"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-14B}"
PREV_MODEL="${PREV_MODEL:-Ninitje/InvariantMind-Worker-v4-14B-Merged}"
TARGET_HF_REPO="${TARGET_HF_REPO:-Ninitje/InvariantMind-Worker-v5-14B-Merged}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/model_forge/training/checkpoints/v5_run}"
AUDIT_REPORT="${WORK_DIR}/audit_v4_vs_base.json"
SFT_DIR="${WORK_DIR}/sft_v5_adapter"
DPO_DIR="${WORK_DIR}/dpo_v5_adapter"
MERGED_DIR="${WORK_DIR}/merged_v5"
PROBE_REPORT="${WORK_DIR}/probe_v5.json"

mkdir -p "${WORK_DIR}"

echo "=== Step 1: Verify or build v5 SFT & v3 DPO datasets ==="
if [[ ! -f "${REPO_ROOT}/data/colony_training_set_v5.jsonl" || ! -f "${REPO_ROOT}/data/colony_dpo_pairs_v3.jsonl" ]]; then
  echo "Building v5 datasets via model_forge.v5_dataset_curator..."
  (cd "${REPO_ROOT}" && python -m model_forge.v5_dataset_curator)
fi

echo "=== Step 2: Internal Layer-Wise SVD/SNR Audit (Base vs v4) + Baseline Probes ==="
python audit_and_select_layers.py \
  --base_model "${BASE_MODEL}" \
  --tuned_model "${PREV_MODEL}" \
  --top_fraction 0.70 \
  --freeze_overdrifted_z 2.0 \
  --run_probes \
  --out "${AUDIT_REPORT}"

echo "=== Step 3: Stage-1 Selective-Layer SFT (worker_v5_14b, 12K context, assistant-only loss) ==="
python train_sft.py \
  --tier worker_v5_14b \
  --layers_from_audit "${AUDIT_REPORT}" \
  --assistant_only_loss \
  --hide_edit_file \
  --output_dir "${SFT_DIR}"

echo "=== Step 4: Stage-2 On-Policy Failure DPO (4K context, colony_dpo_pairs_v3.jsonl) ==="
python train_dpo.py \
  --base_model "${BASE_MODEL}" \
  --adapter_path "${SFT_DIR}" \
  --dpo_data "${REPO_ROOT}/data/colony_dpo_pairs_v3.jsonl" \
  --max_length 4096 \
  --max_prompt_length 2560 \
  --output_dir "${DPO_DIR}"

echo "=== Step 5: BF16 Merge (skip upload before probe gate) ==="
python upload_to_hf.py \
  --tier worker_v5_14b \
  --base_model "${BASE_MODEL}" \
  --adapter_dir "${DPO_DIR}" \
  --merged_dir "${MERGED_DIR}" \
  --repo_id "${TARGET_HF_REPO}" \
  --merge \
  --skip_upload

echo "=== Step 6: Post-Merge Behavioral Probe Gate ==="
python audit_and_select_layers.py \
  --base_model "${BASE_MODEL}" \
  --tuned_model "${MERGED_DIR}" \
  --run_probes \
  --probe_model "${MERGED_DIR}" \
  --out "${PROBE_REPORT}"

if [[ -n "${HF_TOKEN:-}" ]]; then
  echo "=== Step 7: Upload Merged Model Card + Safetensors to Hugging Face (${TARGET_HF_REPO}) ==="
  python upload_to_hf.py \
    --tier worker_v5_14b \
    --base_model "${BASE_MODEL}" \
    --adapter_dir "${MERGED_DIR}" \
    --repo_id "${TARGET_HF_REPO}"
else
  echo "HF_TOKEN not set; skipping Hugging Face upload. Merged model saved at: ${MERGED_DIR}"
fi
