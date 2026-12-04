#!/bin/bash
# ==============================================================================
# InvariantMind-v4 End-to-End Cloud Training Pipeline (SFT -> DPO -> Merge -> HF)
# Base Model: Qwen/Qwen3-14B
# ==============================================================================
set -euo pipefail

export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false

echo "===================================================================="
echo "InvariantMind-v4 Cloud Training Pipeline"
echo "===================================================================="
nvidia-smi

if [ -z "${HF_TOKEN:-}" ]; then
  echo "ERROR: HF_TOKEN environment variable is not set." >&2
  exit 1
fi

echo "--- [0/3] Installing / upgrading training dependencies ---"
pip install -q --upgrade "transformers>=4.51.0" "peft>=0.14.0" "trl>=0.14.0" "bitsandbytes>=0.45.0" "accelerate>=1.2.0" "datasets>=3.0.0" "huggingface_hub>=0.28.0" "hf_transfer" "pyyaml"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "--- [1/3] Stage-1 SFT (worker_v4_14b on colony_training_set_v4.jsonl) ---"
python train_sft.py --tier worker_v4_14b --config config.yaml

echo "--- [2/3] Stage-2 DPO (colony_dpo_pairs_v2.jsonl) ---"
python train_dpo.py \
  --base_model Qwen/Qwen3-14B \
  --adapter_path ./checkpoints/invariant_mind_worker_v4_14b \
  --dpo_data ../../data/colony_dpo_pairs_v2.jsonl \
  --output_dir ./checkpoints/invariant_mind_worker_v4_14b_dpo

echo "--- [3/3] Merging BF16 weights & uploading to Hugging Face ---"
python upload_to_hf.py \
  --tier worker_v4_14b \
  --base_model Qwen/Qwen3-14B \
  --adapter_dir ./checkpoints/invariant_mind_worker_v4_14b_dpo \
  --merged_dir ./merged_v4_14b \
  --repo_id Ninitje/InvariantMind-Worker-v4-14B-Merged \
  --merge

echo "===================================================================="
echo "InvariantMind-v4 Training & Upload COMPLETE!"
echo "===================================================================="
