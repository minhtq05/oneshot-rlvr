"""Rewrite each saved checkpoint's weights in bf16 (halves disk: ~6.2 GB -> ~3.1 GB for 1.5B params).

Training keeps fp32 master weights; only the files on disk change. Eval loads every model with
`dtype="bfloat16"` (PLAN.md 4.1), and vLLM's fp32->bf16 cast is the same round-to-nearest-even as
`Tensor.to(torch.bfloat16)`, so eval results are identical to evaluating the fp32 checkpoint.
Checkpoints are model-only (`save_only_model`), so fp32 weights would not enable resuming either.
"""

from __future__ import annotations

import glob
import json
import os

import torch
from safetensors.torch import load_file, save_file
from transformers import TrainerCallback


def convert_checkpoint_to_bf16(ckpt_dir: str) -> int:
    """Cast floating-point tensors in every *.safetensors file of ckpt_dir to bf16, in place. Returns bytes saved."""
    saved = 0
    for path in sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors"))):
        before = os.path.getsize(path)
        tensors = load_file(path)
        if all(not t.is_floating_point() or t.dtype == torch.bfloat16 for t in tensors.values()):
            continue
        tensors = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous() for k, v in tensors.items()}
        tmp = path + ".tmp"
        save_file(tensors, tmp, metadata={"format": "pt"})
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written weight file
        saved += before - os.path.getsize(path)

    index_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
        files = sorted(set(index["weight_map"].values()))
        index.setdefault("metadata", {})["total_size"] = sum(
            sum(t.numel() * t.element_size() for t in load_file(os.path.join(ckpt_dir, fn)).values()) for fn in files
        )
        with open(index_path, "w") as f:
            json.dump(index, f, indent=2)

    config_path = os.path.join(ckpt_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)
        keys = [k for k in ("dtype", "torch_dtype") if k in config] or ["dtype"]
        for k in keys:
            config[k] = "bfloat16"
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
    return saved


class Bf16CheckpointCallback(TrainerCallback):
    """Runs right after the Trainer writes checkpoint-<step> (Trainer calls on_save after _save_checkpoint)."""

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            if os.path.isdir(ckpt_dir):
                saved = convert_checkpoint_to_bf16(ckpt_dir)
                print(f"[bf16_checkpoint] {ckpt_dir}: saved {saved / 1e9:.2f} GB")
        return control
