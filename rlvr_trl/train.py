"""GRPO training for the 1-shot RLVR reproduction (TRL + colocated vLLM, single GPU).

Usage:
    python -m rlvr_trl.train --config rlvr_trl/configs/pi1.yaml [key=value ...]

Example smoke test (PLAN.md 5.3):
    python -m rlvr_trl.train --config rlvr_trl/configs/pi1.yaml run_name=smoke_pi1 max_steps=10 save_steps=5

Config files are flat YAML. A `base:` key names a parent file (relative to the child) whose values are loaded
first. Keys in SCRIPT_KEYS are consumed here; every other key goes to `trl.GRPOConfig` unchanged, so any
GRPOConfig field can be set from YAML or the command line.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from rlvr_trl.checkpoint_utils import EvalCheckpointCallback
from rlvr_trl.prepare_data import load_train_dataset, prompt_token_lengths
from rlvr_trl.rewards import RandomReward, accuracy_reward, format_reward

# `reward_funcs` in a config lists these names; reward_weights follow the same order. The default
# [accuracy, format] is what E1-E3 use; the spurious-reward extension adds "random".
DEFAULT_REWARD_FUNCS = ["accuracy", "format"]


def build_reward_funcs(names: list[str], script: dict, seed: int) -> list:
    funcs = []
    for name in names:
        if name == "accuracy":
            funcs.append(accuracy_reward)
        elif name == "format":
            funcs.append(format_reward)
        elif name == "random":
            funcs.append(RandomReward(prob=float(script.get("random_reward_prob", 0.5)),
                                      seed=int(script.get("random_reward_seed", seed))))
        else:
            raise ValueError(f"Unknown reward function {name!r}; expected accuracy, format or random")
    return funcs


SCRIPT_KEYS = {
    "reward_funcs",
    "random_reward_prob",
    "random_reward_seed",
    "model_name_or_path",
    "train_file",
    "stop_token_ids",
    "attn_implementation",
    "max_prompt_length",
    "mlflow_experiment",
    "mlflow_tracking_uri",
    "save_bf16",
    "restore_base_metadata",
}

REPO_ROOT = Path(__file__).resolve().parents[1]

# The system prompt Qwen2.5-Math's chat template inserts by default. It must equal the eval prompt
# (`qwen25-math-cot` in Qwen2.5-Eval/evaluation/utils.py), since that is the format the paper trained on.
EXPECTED_PREFIX = (
    "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
    "<|im_start|>user\n"
)
EXPECTED_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


def load_config(path: str) -> dict:
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base is not None:
        merged = load_config(str(path.parent / base))
        merged.update(cfg)
        cfg = merged
    return cfg


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override must be key=value, got {item!r}")
        cfg[key] = yaml.safe_load(value)
    return cfg


def check_chat_template(tokenizer, prompt: list[dict]) -> None:
    rendered = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False)
    expected = EXPECTED_PREFIX + prompt[-1]["content"] + EXPECTED_SUFFIX
    if rendered != expected:
        raise RuntimeError(
            "Chat template render does not match the qwen25-math-cot format.\n"
            f"--- rendered ---\n{rendered!r}\n--- expected ---\n{expected!r}"
        )


def setup_mlflow(script: dict) -> None:
    """Configure the HF Trainer's MLflowCallback via env vars; explicit env vars take precedence over the config."""
    if "mlflow_experiment" in script:
        os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", script["mlflow_experiment"])
    uri = script.get("mlflow_tracking_uri")
    if uri:
        prefix = "sqlite:///"
        if uri.startswith(prefix) and not os.path.isabs(uri[len(prefix):]):
            uri = prefix + str(REPO_ROOT / uri[len(prefix):])  # same DB regardless of the launch directory
        os.environ.setdefault("MLFLOW_TRACKING_URI", uri)
    # Never upload checkpoints as MLflow artifacts (3 GB each); they stay in outputs/.
    os.environ.setdefault("HF_MLFLOW_LOG_ARTIFACTS", "FALSE")
    # GPU memory/utilization alongside the training metrics (needs psutil + nvidia-ml-py).
    os.environ.setdefault("MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING", "true")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="key=value overrides (values parsed as YAML)")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.overrides)
    script = {k: cfg.pop(k) for k in list(cfg) if k in SCRIPT_KEYS}
    cfg.setdefault("output_dir", os.path.join("outputs", cfg["run_name"]))
    setup_mlflow(script)

    model_id = script["model_name_or_path"]
    stop_token_ids = list(script.get("stop_token_ids") or [])

    # vLLM reads generation_config.json from disk and Qwen2.5-Math-1.5B (base) only lists <|endoftext|> as EOS,
    # so <|im_end|> has to be passed as an explicit stop token (PLAN.md 2.2).
    gen_kwargs = dict(cfg.pop("generation_kwargs", None) or {})
    if stop_token_ids:
        gen_kwargs.setdefault("stop_token_ids", stop_token_ids)
    cfg["generation_kwargs"] = gen_kwargs

    training_args = GRPOConfig(**cfg)

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # fp32 master weights + bf16 autocast (`bf16: true`), as verl's FSDP mixed precision does.
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
        attn_implementation=script.get("attn_implementation", "sdpa"),
    )
    # TRL ends a completion at any id in model.generation_config.eos_token_id (completion mask and the
    # clipped_ratio metric), so add the stop tokens there too.
    eos = model.generation_config.eos_token_id
    eos = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))
    model.generation_config.eos_token_id = eos + [t for t in stop_token_ids if t not in eos]

    train_dataset = load_train_dataset(script["train_file"])
    check_chat_template(tokenizer, train_dataset[0]["prompt"])

    # verl drops nothing here in practice (all prompts are short), but enforce max_prompt_length like verl does.
    max_prompt_length = script.get("max_prompt_length")
    if max_prompt_length:
        lens = prompt_token_lengths(train_dataset, tokenizer)
        keep = [i for i, n in enumerate(lens) if n <= max_prompt_length]
        if len(keep) < len(lens):
            print(f"[train] dropping {len(lens) - len(keep)} prompts longer than {max_prompt_length} tokens")
            train_dataset = train_dataset.select(keep)
        print(f"[train] {len(train_dataset)} prompts, max prompt length {max(lens)} tokens")

    callbacks = []
    if script.get("save_bf16", False) or script.get("restore_base_metadata", False):
        callbacks.append(
            EvalCheckpointCallback(
                base_model=model_id if script.get("restore_base_metadata", False) else None,
                bf16=script.get("save_bf16", False),
            )
        )

    reward_names = list(script.get("reward_funcs") or DEFAULT_REWARD_FUNCS)
    reward_funcs = build_reward_funcs(reward_names, script, training_args.seed)
    if training_args.reward_weights is not None and len(training_args.reward_weights) != len(reward_funcs):
        raise ValueError(f"reward_weights {training_args.reward_weights} must have one entry per reward function "
                         f"{reward_names}")

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        callbacks=callbacks or None,
    )
    print(f"[train] eos_token_ids={trainer.eos_token_ids} generation_kwargs={gen_kwargs}")
    print(
        f"[train] prompts/step={training_args.generation_batch_size // training_args.num_generations} "
        f"completions/step={training_args.generation_batch_size} reward_funcs={reward_names} "
        f"reward_weights={training_args.reward_weights}"
    )
    random_funcs = [f for f in reward_funcs if isinstance(f, RandomReward)]
    if random_funcs:
        print(f"[train] random reward: p={random_funcs[0].prob} seed={random_funcs[0].seed}")
    # Off-policy minibatches are what let the PPO clip act (Shao et al.'s mechanism for random-reward gains).
    # With one optimizer step per generation the importance ratio is exactly 1 and the clip never binds.
    opt_steps_per_gen = training_args.steps_per_generation * training_args.num_iterations
    opt_steps_per_gen //= training_args.gradient_accumulation_steps
    print(f"[train] optimizer steps per generation batch = {max(opt_steps_per_gen, 1)} "
          f"({'PPO clip can act' if opt_steps_per_gen > 1 else 'fully on-policy, ratio = 1, clip inactive'})")
    # The Trainer also saves a checkpoint at the last step, so checkpoint-{max_steps} always exists.
    trainer.train()


if __name__ == "__main__":
    main()
