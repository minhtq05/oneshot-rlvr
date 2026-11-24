"""Make saved checkpoints small and loadable by the eval stack (vLLM 0.6.3 + transformers 4.45.2).

Two in-place steps, applied by `EvalCheckpointCallback` right after the Trainer writes checkpoint-<step>:

1. bf16 weights (halves disk: ~6.2 GB -> ~3.1 GB). Training keeps fp32 master weights; only the files on disk
   change. Eval loads every model with dtype="bfloat16" (PLAN.md 4.1) and vLLM's fp32->bf16 cast is the same
   round-to-nearest-even as Tensor.to(torch.bfloat16), so eval results are identical.

2. Base-model metadata files. Training runs transformers 5, which writes config.json (`rope_parameters` instead of
   `rope_theta`, `dtype` instead of `torch_dtype`) and tokenizer files (list-valued `extra_special_tokens`, no
   vocab.json/merges.txt) in a format transformers 4.x does not read correctly. RL only changes the weights, and
   transformers 5 writes the same 338 tensor names as the base repo (tied lm_head omitted, as in the base), so we
   replace the metadata with the base model's original files. Every checkpoint then loads exactly like the base
   model does in the E0 eval.

CLI, for checkpoints saved before this existed (idempotent):
    python -m rlvr_trl.checkpoint_utils outputs/pi1_r128 [--base-model Qwen/Qwen2.5-Math-1.5B]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil

from transformers import TrainerCallback

BASE_METADATA_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
]
# Written by transformers 5 but absent from the base repo (the chat template lives in tokenizer_config.json there).
STALE_FILES = ["chat_template.jinja", "special_tokens_map.json", "added_tokens.json"]


def fetch_base_metadata(base_model: str) -> dict[str, str]:
    """Local paths of the base model's metadata files (HF Hub id or local directory)."""
    if os.path.isdir(base_model):
        paths = {f: os.path.join(base_model, f) for f in BASE_METADATA_FILES}
        missing = [f for f, p in paths.items() if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"{base_model} lacks {missing}")
        return paths
    from huggingface_hub import hf_hub_download

    return {f: hf_hub_download(base_model, f) for f in BASE_METADATA_FILES}


def convert_weights_to_bf16(ckpt_dir: str) -> int:
    """Cast floating-point tensors in every *.safetensors file of ckpt_dir to bf16, in place. Returns bytes saved."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    saved = 0
    for path in sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors"))):
        with safe_open(path, "pt") as f:  # header only: skip files that are already bf16 without loading them
            dtypes = {f.get_slice(k).get_dtype() for k in f.keys()}
        if not dtypes & {"F32", "F16", "F64"}:
            continue
        before = os.path.getsize(path)
        tensors = load_file(path)
        tensors = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous() for k, v in tensors.items()}
        tmp = path + ".tmp"
        save_file(tensors, tmp, metadata={"format": "pt"})
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written weight file
        saved += before - os.path.getsize(path)

    index_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
        total = 0
        for fn in sorted(set(index["weight_map"].values())):
            with safe_open(os.path.join(ckpt_dir, fn), "pt") as f:
                for k in f.keys():
                    sl = f.get_slice(k)
                    n = 1
                    for d in sl.get_shape():
                        n *= d
                    total += n * (2 if sl.get_dtype() in ("BF16", "F16") else 4)
        index.setdefault("metadata", {})["total_size"] = total
        with open(index_path, "w") as f:
            json.dump(index, f, indent=2)
    return saved


def set_config_dtype_bf16(ckpt_dir: str) -> None:
    """Only needed when the base config is not restored (restore_base_metadata brings torch_dtype=bfloat16)."""
    config_path = os.path.join(ckpt_dir, "config.json")
    if not os.path.exists(config_path):
        return
    with open(config_path) as f:
        config = json.load(f)
    for k in [k for k in ("dtype", "torch_dtype") if k in config] or ["torch_dtype"]:
        config[k] = "bfloat16"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)


def restore_base_metadata(ckpt_dir: str, base_files: dict[str, str]) -> None:
    """Replace config/tokenizer files with the base model's originals; remove transformers-5-only extras."""
    for name, src in base_files.items():
        tmp = os.path.join(ckpt_dir, name + ".tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, os.path.join(ckpt_dir, name))
    for name in STALE_FILES:
        path = os.path.join(ckpt_dir, name)
        if os.path.exists(path):
            os.remove(path)


def prepare_checkpoint(ckpt_dir: str, base_files: dict[str, str] | None, bf16: bool = True) -> int:
    saved = convert_weights_to_bf16(ckpt_dir) if bf16 else 0
    if base_files:
        restore_base_metadata(ckpt_dir, base_files)
    elif bf16:
        set_config_dtype_bf16(ckpt_dir)
    return saved


class EvalCheckpointCallback(TrainerCallback):
    """Runs right after the Trainer writes checkpoint-<step> (Trainer calls on_save after _save_checkpoint)."""

    def __init__(self, base_model: str | None, bf16: bool = True):
        # Fetch up front so a missing file or network problem fails before training, not at the first save.
        self.base_files = fetch_base_metadata(base_model) if base_model else None
        self.bf16 = bf16

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            if os.path.isdir(ckpt_dir):
                saved = prepare_checkpoint(ckpt_dir, self.base_files, self.bf16)
                print(
                    f"[checkpoint_utils] {ckpt_dir}: bf16 saved {saved / 1e9:.2f} GB, "
                    f"base metadata {'restored' if self.base_files else 'kept'}"
                )
        return control


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Math-1.5B")
    ap.add_argument("--no-bf16", action="store_true")
    args = ap.parse_args()

    base_files = fetch_base_metadata(args.base_model)
    ckpts = sorted(
        (d for d in glob.glob(os.path.join(args.run_dir, "checkpoint-*")) if re.search(r"checkpoint-\d+$", d)),
        key=lambda d: int(d.rsplit("-", 1)[1]),
    )
    if not ckpts:
        raise SystemExit(f"No checkpoint-* directories in {args.run_dir}")
    for d in ckpts:
        saved = prepare_checkpoint(d, base_files, bf16=not args.no_bf16)
        print(f"[checkpoint_utils] {d}: bf16 saved {saved / 1e9:.2f} GB, base metadata restored")


if __name__ == "__main__":
    main()
