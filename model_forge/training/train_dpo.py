"""
Direct Preference Optimization (DPO) Script for InvariantMind-v1
Aligns the model to reject scale-dependent artifacts and endorse quorum-verified invariants
using the Colony's peer-review debate records.
"""

import os
import argparse
import yaml
import re
import json

def parse_args():
    parser = argparse.ArgumentParser(description="DPO alignment for InvariantMind")
    parser.add_argument("--adapter_path", required=True, help="Path to SFT adapter checkpoint")
    parser.add_argument("--base_model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B")
    parser.add_argument("--dpo_data", default="../../data/colony_dpo_pairs_v1.jsonl")
    parser.add_argument("--output_dir", default="./checkpoints/invariant_mind_dpo")
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--max_prompt_length", type=int, default=2560)
    return parser.parse_args()


def normalize_qwen3_think_blocks(text: str) -> str:
    """Collapse empty '<think>\\n\\n</think>\\n\\n<think>...' wrappers into a single <think> block."""
    if not isinstance(text, str):
        return text
    return re.sub(r"<think>\s*</think>\s*<think>", "<think>", text)


def load_dpo_dataset(path: str):
    from datasets import Dataset

    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                for key in ("prompt", "chosen", "rejected"):
                    if key in row and isinstance(row[key], str):
                        row[key] = normalize_qwen3_think_blocks(row[key])
                pairs.append(row)
    return Dataset.from_list(pairs)

def main():
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
        TrainingArguments,
    )
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    try:
        from trl import DPOConfig, DPOTrainer
    except ImportError:
        from trl import DPOTrainer
        DPOConfig = TrainingArguments

    args = parse_args()
    print("=" * 60)
    print("🎯 Launching InvariantMind-v1 Direct Preference Optimization (DPO)")
    print(f"Base Model: {args.base_model}")
    print(f"SFT Adapter: {args.adapter_path}")
    print("=" * 60)
    
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )
    
    # Load base model + SFT adapter
    import inspect
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_init_sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    model_kwargs = {
        "quantization_config": bnb_cfg,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if "dtype" in model_init_sig.parameters:
        model_kwargs["dtype"] = compute_dtype
    else:
        model_kwargs["torch_dtype"] = compute_dtype

    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    model = PeftModel.from_pretrained(base_model, args.adapter_path, is_trainable=True)
    
    dataset = load_dpo_dataset(args.dpo_data)
    print(f"Loaded {len(dataset)} preference pairs.")
    
    arg_sig = inspect.signature(DPOConfig.__init__)
    training_kwargs = {
        "output_dir": args.output_dir,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "learning_rate": 5e-5,
        "num_train_epochs": 1,
        "lr_scheduler_type": "cosine",
        "logging_steps": 5,
        "bf16": torch.cuda.is_bf16_supported(),
        "save_strategy": "epoch",
        "gradient_checkpointing": True,
        "report_to": "none",
        "beta": 0.1,
        "max_length": args.max_length,
        "max_prompt_length": args.max_prompt_length,
    }
    if "warmup_ratio" in arg_sig.parameters:
        training_kwargs["warmup_ratio"] = 0.1
    elif "warmup_steps" in arg_sig.parameters:
        training_kwargs["warmup_steps"] = 0.1
        
    filtered_args = {k: v for k, v in training_kwargs.items() if k in arg_sig.parameters}
    training_args = DPOConfig(**filtered_args)
    
    dpo_sig = inspect.signature(DPOTrainer.__init__)
    dpo_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": dataset,
    }
    if "ref_model" in dpo_sig.parameters:
        dpo_kwargs["ref_model"] = None
    if "tokenizer" in dpo_sig.parameters:
        dpo_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in dpo_sig.parameters:
        dpo_kwargs["processing_class"] = tokenizer
    if "beta" in dpo_sig.parameters:
        dpo_kwargs["beta"] = 0.1
    if "max_length" in dpo_sig.parameters:
        dpo_kwargs["max_length"] = args.max_length
    if "max_prompt_length" in dpo_sig.parameters:
        dpo_kwargs["max_prompt_length"] = args.max_prompt_length

    dpo_trainer = DPOTrainer(**dpo_kwargs)
    
    dpo_trainer.train()
    dpo_trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"✅ DPO alignment complete! Saved to {args.output_dir}")

if __name__ == "__main__":
    main()
