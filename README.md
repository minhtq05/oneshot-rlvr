# rlvr_trl: 1-shot RLVR reproduction with TRL + vLLM

Minimal reimplementation of the paper's verl setup for E0–E3 (see `../PLAN.md`). Run all commands from the
**repo root**. The two reference repos `One-Shot-RLVR/` and `verl/` are read-only.

```
rlvr_trl/
  math_grader.py          verbatim copy of verl reward_score/utils/utils.py
  rewards.py              accuracy_reward (deepscaler.compute_score) + format_reward + RandomReward (extension)
  prepare_data.py         verl parquet -> {prompt, ground_truth}
  train.py                YAML -> GRPOConfig -> GRPOTrainer
  checkpoint_utils.py     on_save callback: bf16 weights + base model's config/tokenizer files (eval compatibility)
  configs/                base.yaml + pi1 / dsr_sub / format_dsr_sub / smoke_pi1 (+ pi1_spurious_clip, § 4)
  eval/math_eval.patch    small patch to Qwen2.5-Eval's math_eval.py
  eval/setup_eval.sh      makes the patched copy at eval/qwen_eval/
  eval/run_eval_ckpts.sh  evaluates every checkpoint of a run (or the base model)
  eval/aggregate.py       all report tables + figures for E0-E3 (one command, see "Report" below)
  eval/plots.py           the four presentation figures
  eval/training_log.py    per-step training metrics from trainer_state.json (no MLflow needed)
  eval/prune.py           after eval: keep only best-avg + final checkpoint weights
  tests/test_rewards.py   reward tests incl. equivalence with verl's compute_score
  tests/test_checkpointing.py  bf16 conversion is bit-identical to a cast; prune safety checks
  tests/test_aggregate.py      report: smoke run excluded, checkpoint picks, matched steps, all files written
```

## 1. Environments

```bash
# train venv
uv venv .venv-train -p 3.12 && source .venv-train/bin/activate
uv pip install -r rlvr_trl/requirements-train.txt
python -m pytest rlvr_trl/tests -q          # reward + checkpointing tests
deactivate

# eval venv, Python 3.12. Separate because Qwen2.5-Eval pins sympy 1.12 / antlr4 4.11.1, which caps vLLM at
# 0.6.3.post1 (torch 2.4.0). setup_eval.sh pins vllm==0.6.3.post1 and transformers==4.45.2 (vLLM 0.6.3 breaks
# on transformers 5: no `all_special_tokens_extended`) and skips the unneeded flash_attn requirement.
# Already have a broken eval venv? Fix it in place:
#   uv pip install "vllm==0.6.3.post1" "transformers==4.45.2"
uv venv .venv-eval -p 3.12 && source .venv-eval/bin/activate
uv pip install pip && bash rlvr_trl/eval/setup_eval.sh --install
uv pip install -r rlvr_trl/requirements-eval.txt
```

Already verified locally (CPU) and baked into `train.py`:
- TRL's chat-template render of the training prompts equals the `qwen25-math-cot` eval format exactly
  (`train.py` re-checks this at startup and aborts on mismatch).
- Qwen2.5-Math-1.5B's `generation_config.json` lists only `<|endoftext|>` (151643) as EOS. `train.py`
  therefore passes `stop_token_ids=[151645, 151643]` to vLLM and adds 151645 to the model's EOS list, which
  TRL uses for the completion mask and the `completions/clipped_ratio` metric.
- Longest prompt: 857 tokens (DSR-sub), under `max_prompt_length=1024`, so nothing is dropped.
- A 2-step CPU run with a tiny Qwen2 model (HF generation, no vLLM) runs end to end. It logs both rewards,
  `entropy`, `policy_loss` and `kl`, and saves vLLM-loadable checkpoints.

## 2. Execution order (PLAN.md 5)

```bash
# Step 2: E0 base eval (gate: 6-benchmark avg within ~1-1.5 of 17.6, MATH500 ~36)
source .venv-eval/bin/activate
bash rlvr_trl/eval/run_eval_ckpts.sh --base
python -m rlvr_trl.eval.aggregate

# Step 3 (unnecessary): smoke test (10 steps, ckpts at 5 and 10), then evaluate one checkpoint end to end
source .venv-train/bin/activate
python -m rlvr_trl.train --config rlvr_trl/configs/smoke_pi1.yaml
source .venv-eval/bin/activate
bash rlvr_trl/eval/run_eval_ckpts.sh outputs/smoke_pi1 10

# Steps 4-6: E2 (headline), E3, E1. Use nohup/tmux, since each run takes hours
python -m rlvr_trl.train --config rlvr_trl/configs/pi1.yaml
python -m rlvr_trl.train --config rlvr_trl/configs/dsr_sub.yaml
python -m rlvr_trl.train --config rlvr_trl/configs/format_dsr_sub.yaml
python -m rlvr_trl.train --config rlvr_trl/configs/pi1_spurious_clip.yaml

# In case OOM:
python -m rlvr_trl.train --config rlvr_trl/configs/dsr_sub.yaml \
  per_device_train_batch_size=8 gradient_accumulation_steps=32 steps_per_generation=32

# Step 7: checkpoint evals (resumable), pruning, aggregation.
# Evaluate each run right after it finishes, before starting the next, so pruning keeps disk low.
bash rlvr_trl/eval/run_eval_ckpts.sh --prune outputs/pi1_r128
bash rlvr_trl/eval/run_eval_ckpts.sh --prune outputs/dsr_sub
bash rlvr_trl/eval/run_eval_ckpts.sh --prune outputs/format_dsr_sub
bash rlvr_trl/eval/run_eval_ckpts.sh --prune outputs/pi1_spurious_clip
python -m rlvr_trl.eval.aggregate           # -> reports/ (see "Report" below)
```

**Report** (`python -m rlvr_trl.eval.aggregate`, eval venv). It covers only the E0–E3 + X1 runs (`base`,
`format_dsr_sub`, `pi1_r128`, `dsr_sub`, `pi1_spurious_clip`), so the smoke run is left out. Use `--runs` to choose others. It can be
re-run any time, including mid-sweep: incomplete checkpoints are marked and never picked as best. Everything is
written to `reports/`:

| File | Content |
|---|---|
| `summary.md` | All tables below with notes, ready to paste |
| `main_results.csv` | Paper Tab. 8 format: best-avg and final checkpoint per run, the paper's row, and `\boxed{}` % (paper's from Tab. 14) |
| `per_benchmark_best.csv` | Best score per benchmark and the step it came from (paper Tab. 9 style) |
| `matched_step_pi1.csv` | Our π1 run vs. paper Tab. 15 at the same steps (0/20/60/500; our checkpoint within ±10 steps) |
| `training_summary.csv` | Reward at start/end, first step with a 10-step mean ≥ 0.95, entropy, length, s/step, GPU hours |
| `results_summary.png` | Headline dot plot: ours (final, best-avg) vs. paper, MATH500 and the 6-benchmark average |
| `eval_curves.png` | MATH500, the 6-benchmark average and the MATH500 `\boxed{}` % vs. step, with the paper's Tab. 15 points |
| `eval_benchmarks.png` | Each of the 6 benchmarks vs. step |
| `training_curves.png` | Train accuracy, train `\boxed{}` ratio, entropy, response length, KL (log scale) and truncation vs. step |
| `post_saturation.csv` / `.png` | Paper Fig. 2: train accuracy vs. test average; test gain after train accuracy reaches 95% |
| `reflection_words.png` | Paper Fig. 4 (right): % of eval responses with "rethink"/"recheck"/"recalculate" (needs the saved eval generations) |
| `results_long.csv`, `results_wide.csv`, `training_log.csv` | The raw data behind every figure |

The training curves come from `trainer_state.json` in the latest checkpoint, which pruning keeps.
`training_log.csv` also preserves them, so the report doesn't depend on the checkpoints or on MLflow.

**Pruning** (`--prune`, or `python -m rlvr_trl.eval.prune <run_dir> [--dry-run]`) deletes
`<run_dir>/checkpoint-*` except the best-avg and the final checkpoint. It refuses to delete anything
unless every checkpoint in the run has all 6 benchmark metrics. It never touches `<run_dir>/eval/`, which holds
the metrics and saved generations that `aggregate.py` reads, so the curves and the table are unaffected.
Don't prune the smoke run before you've looked at it.

Any config value can be overridden on the command line, e.g.
`python -m rlvr_trl.train --config rlvr_trl/configs/pi1.yaml max_steps=300 vllm_enable_sleep_mode=true`.
To keep 256 completions/step after changing `per_device_train_batch_size`, set
`gradient_accumulation_steps` and `steps_per_generation` to the same value, with
batch × accumulation = 256. For the fallback of 16 prompts × 8, use batch × accumulation = 128.

**Logging (MLflow).** All runs log to the experiment `oneshot-rlvr-trl` in `mlflow.db` at the repo root:
- every training metric each step, all config values as params, and GPU/CPU system metrics
- checkpoints are not uploaded (`HF_MLFLOW_LOG_ARTIFACTS=FALSE`)

To view it, run the command below and open the port VSCode forwards:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
- `MLFLOW_TRACKING_URI` / `MLFLOW_EXPERIMENT_NAME` env vars override the config, e.g. to use a tracking server.
- TRL's completions table is wandb/trackio-only. With MLflow, the samples are in
  `outputs/<run>/completions/completions_<step>.parquet`: prompt, completion, both rewards and advantage for every
  completion at every step.
- The same per-step metrics are also in `trainer_state.json` (`log_history`) of each checkpoint, including the
  final one that pruning keeps.

**What to check in the smoke test (MLflow / console):**
- `rewards/accuracy_reward/mean` > 0 at step 1 (about 0.06 expected on π1)
- `kl` ≈ 0 at the start
- `completions/mean_length` well below 3072 and `completions/clipped_ratio` low
- `entropy_coef` = 0.001 is logged, and the console shows `step_time` (seconds/step) for the schedule decision
  in PLAN.md 3
- no OOM. If it OOMs: `vllm_enable_sleep_mode=true`, then a lower `vllm_gpu_memory_utilization`, then a
  smaller per-device batch with more accumulation.

**Checkpoint format:** training runs transformers 5 and eval runs transformers 4.45.2, and transformers 5 writes
`config.json` and tokenizer files that 4.45.2 misreads. With them, `rope_theta` silently falls back to the
default, and `<|im_end|>` is no longer a special token. `restore_base_metadata: true` therefore replaces those
files in each checkpoint with the base model's originals; RL only changes the weights. Verified on CPU with the
real model: a fixed checkpoint loads in 4.45.2 with bit-identical weights, the same tokenization and the same
config as the base model. `run_eval_ckpts.sh` refuses checkpoints still in the transformers-5 format. Fix older
checkpoints with `python -m rlvr_trl.checkpoint_utils outputs/<run>` (train venv, idempotent).

**Disk:** training keeps fp32 master weights, but `save_bf16: true` rewrites each saved checkpoint in bf16
(≈3.1 GB instead of ≈6.2 GB; see `checkpoint_utils.py`). Eval loads every model in bf16, and the cast is
bit-identical (tested), so eval results don't change. Checkpoints are model-only, so fp32 weights wouldn't
allow resuming either. Peak disk is about 10 × 3.1 ≈ 31 GB for the run being evaluated, plus 2 × 3.1 GB for each
pruned run.

## 3. Deviations from the paper's verl run

| Item | Paper (verl) | Here | Why / effect |
|---|---|---|---|
| Batch | 128 prompts × 8 | 32 prompts × 8 | Fits the 1-GPU budget; compare at matched *steps* |
| Steps | 2000 (best ckpt often late) | 500 (or 300) | Deadline; late post-saturation gains not covered |
| Entropy bonus | `pg − 0.001·H`, H = token-mean per micro-batch | TRL built-in `entropy_coef=0.001`: the same per-micro-batch token-mean, averaged over accumulation steps | TRL 1.18 has this natively, so the planned `grpo_entropy.py` subclass is unnecessary. Entropy is on temperature-scaled logits in both |
| PG aggregation | token-mean per micro-batch | `loss_type=dapo`: token-mean over the whole 256-completion batch | Closest TRL option; both are token-level |
| KL | `low_var_kl` (k3, clamped ±10), coef 0.001 | k3 unclamped, `beta=0.001` | The clamp rarely binds at this β |
| IS correction | none | `vllm_importance_sampling_correction=false` | Matches verl and skips an extra forward pass |
| Reward input | decode(prompt + response) | completion only | Identical for the outcome reward (tested); required for the format reward |
| Format reward | not released | non-empty `extract_answer(completion)` | Paper App. C.2.3 definition |
| Grader timeout | none | 10 s SIGALRM per answer (scores 0 on timeout) | Guards long runs against a sympy hang |
| Eval precision | checkpoints evaluated in fp32 | everything in bf16 | Keeps base and checkpoints comparable (paper Tab. 7: fp32 ≈ +2 avg) |
| Eval harness | `sort(request_id)`, stop ids only if the path contains "qwen2" | patched: no sort, stop ids always | Newer vLLM / checkpoint paths; generation settings otherwise identical |
| Seeds | 1 | 1 (`seed: 0`) | Same as the paper |

## 4. Extension X1: spurious (random) reward with an active clip on π1

Motivated by Shao et al. 2025, "Spurious Rewards: Rethinking Training Signals in RLVR": on Qwen2.5-Math, GRPO with a
reward that carries no information about correctness can still raise MATH500, and the paper traces this to the PPO
clipping bias. X1 asks whether that happens in the 1-shot setting.

`configs/pi1_spurious_clip.yaml` (run `pi1_spurious_clip`) differs from E2 (π1) in two ways:
- **Reward:** Bernoulli(0.5) per completion, independent of the text (seeded RNG, `RandomReward` in `rewards.py`).
- **Clip active:** `steps_per_generation: 32`. One 512-completion generation (64 prompts × 8) feeds 2 optimizer steps
  of 256, so the second step is off-policy and the importance ratio can leave [0.8, 1.2]. E2, like the paper's verl
  run, takes one optimizer step per generation: the ratio is exactly 1 (TRL skips the old log-probs) and the clip
  never binds. Without the clip, a reward independent of the output gives a zero-mean policy gradient.

```bash
source .venv-train/bin/activate
python -m rlvr_trl.train --config rlvr_trl/configs/pi1_spurious_clip.yaml
source .venv-eval/bin/activate
bash rlvr_trl/eval/run_eval_ckpts.sh --prune outputs/pi1_spurious_clip
python -m rlvr_trl.eval.aggregate           # X1 is in the default run list (skipped until it has eval results)
```

- The startup log prints `optimizer steps per generation batch = 2 (PPO clip can act)`.
- Accuracy and format are still computed with weight 0, so `rewards/accuracy_reward/mean` (does the model
  get π1 right by accident?) and the train `\boxed{}` ratio are logged as for E2. `rewards/random_reward/mean`
  should hover around 0.5.
- `clip_ratio/region_mean` (`clip_ratio` in `reports/training_log.csv`) shows how often the clip binds. TRL logs
  rewards only on the step that generates. The second step of each batch (`generated = 0` in the CSV) logs only
  loss-side metrics, and it is the only step where the clip can bind. The "Training dynamics" table in
  `summary.md` reports the mean over those steps; `clip_low`/`clip_high` split it by side.
- Watch entropy and response length: long, rambling completions make steps slower (`completions/clipped_ratio`).
- Steps, the optimizer batch and total completions match E2, so compare at matched steps. Each step adds one no-grad
  forward pass for the old log-probs.
