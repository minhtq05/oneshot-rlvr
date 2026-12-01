# Plan: Minimal reproduction of 1-shot RLVR with TRL + vLLM on 1×H100

## Handoff (read first in a new session)

- **Status (2026-11-23):** code written in `rlvr_trl/`; `rlvr_trl/README.md` is the runbook. Verified locally on CPU: the reward tests pass (29, incl. equivalence with verl's `compute_score`), the chat-template render matches `qwen25-math-cot`, the stop tokens are wired in (base EOS is 151643 only), all configs build a valid `GRPOConfig`, a 2-step tiny-model training run works end to end, and `aggregate.py` works on synthetic outputs. **Next: Section 5 step 1 on the H100 (envs), then step 2 (E0 gate).**
- **Change vs. this plan:** TRL is pinned to 1.18.2, which has a built-in `entropy_coef`. It uses the same per-micro-batch token-mean as verl, so `grpo_entropy.py` (Section 2.4) was not written; `configs/base.yaml` sets `entropy_coef: 0.001`. TRL 1.x also removed `max_prompt_length`, so `train.py` enforces it itself. `vllm_importance_sampling_correction` is off to match verl.
- **Disk (decided 2026-11-23):** checkpoints are rewritten in bf16 on save (`save_bf16: true`). After each run's eval sweep, `run_eval_ckpts.sh --prune` keeps only the best-avg and final checkpoint weights; all eval outputs are kept. Every checkpoint is still saved and evaluated, so the curves are complete.
- **References:**
  - The paper is `paper.pdf` and the proposal is `proposal.pdf`. The numbers we need from both are already copied into this file.
  - `One-Shot-RLVR/` is the paper's repo (train scripts, data parquet files, `Qwen2.5-Eval/`).
  - `verl/` is upstream verl with the paper's changes applied. Run `git -C verl diff` to see them.
- **Do not modify** `One-Shot-RLVR/` or `verl/`. All new code goes in `rlvr_trl/`. The only exception is the small eval patch in Section 4.1: apply it to a copy of `Qwen2.5-Eval/evaluation`, or keep it as a `.patch` file.
- **Where things run:** code is written in this folder on a Mac with no GPU. Training and eval run on a single H100 machine that runs on a VSCode server.
- **Extension (added 2026-12-01):** the only extension is X1 `pi1_spurious_clip`: E2 (π1) with a random Bernoulli(0.5) reward and 2 optimizer steps per generation so the PPO clip can act (after Shao et al. 2025). Design: `rlvr_trl/README.md` § 4.
- **Open decision:** the final step count and batch size depend on the deadline (ends in a week and we must start now) and on the per-step time measured in the smoke test (Section 3).

## 0. Scope

**In scope.** These cover result 1 of the proposal, the main comparison in Fig. 1 and Tab. 8, on Qwen2.5-Math-1.5B:

| # | Run | Train data | Reward | Paper reference (best-avg ckpt, Tab. 8) |
|---|-----|-----------|--------|------------------------------------------|
| E0 | Base model eval | – | – | MATH500 36.0 · AIME24 6.7 · AMC23 28.1 · Minerva 8.1 · Olympiad 22.2 · AIME25 4.6 · **Avg 17.6** |
| E1 | Format-reward baseline | DSR-sub (1209) | 1 if a `\boxed{}` answer can be parsed | 65.0 · 8.3 · 45.9 · 17.6 · 29.9 · 5.4 · **28.7** |
| E2 | 1-shot RLVR | {π1} (×128 copies) | outcome (0/1 correctness) | 72.8 · 15.4 · 51.6 · 29.8 · 33.5 · 7.1 · **35.0** |
| E3 | Full-set RLVR | DSR-sub (1209) | outcome | 73.6 · 17.1 · 50.6 · 32.4 · 33.6 · 8.3 · **35.9** |

**Out of scope:** π13 and {π1, π13}; Llama-3.2-3B; the loss ablation; historical-variance re-ranking; ARC; and the proposal's extension (the proxy score).

**What counts as reproduced** (from the proposal): the method ordering **E3 ≈ E2 > E1 > E0** holds at matched steps, and the absolute numbers are in the right range. Because we run a shortened schedule (Section 3), we expect lower numbers than the paper's 2000-step runs. We will compare against the paper's curves at the same step, not only against its final numbers.

---

## 1. What the paper's code actually does

These are the facts the reimplementation has to match. They come from `One-Shot-RLVR/scripts/train/*.sh`, `verl/verl/trainer/config/ppo_trainer.yaml`, and `git diff` in `verl/`.

### 1.1 Training hyperparameters (verl → TRL mapping)

| verl setting (paper) | Value | TRL `GRPOConfig` equivalent | Notes |
|---|---|---|---|
| `algorithm.adv_estimator` | `grpo` | GRPOTrainer, `scale_rewards="group"` (default) | A = (r − mean_group) / (std_group + ε) |
| `rollout.n` | 8 | `num_generations=8` | |
| `data.train_batch_size` | 128 prompts | **reduced, see Section 3** | 128×8 = 1024 completions/step in the paper |
| `ppo_mini_batch_size` | 128 (= batch) | `num_iterations=1`, `steps_per_generation = gradient_accumulation_steps` | **1 optimizer step per rollout, fully on-policy**, so the PPO clip is inactive, as in the paper |
| `ppo_epochs` | 1 | `num_iterations=1` | |
| `clip_ratio` | 0.2 | `epsilon=0.2` | |
| `optim.lr` | 1e-6, constant, no warmup | `learning_rate=1e-6`, `lr_scheduler_type="constant"`, `warmup_ratio=0` | TRL's default scheduler is linear, so this must be overridden |
| weight decay | 0.01 (hard-coded AdamW in `fsdp_workers.py`) | `weight_decay=0.01` | TRL's default is 0 |
| `grad_clip` | 1.0 | `max_grad_norm=1.0` | |
| `use_kl_loss`, `kl_loss_coef`, `kl_loss_type` | True, 0.001, `low_var_kl` (k3, clamped ±10) | `beta=0.001` (TRL uses the k3 estimator) | Needs a ref model. TRL loads it automatically when beta > 0 |
| `entropy_coeff` | 0.001 (loss = pg − 0.001·H, i.e. an entropy *bonus*; the paper writes α = −0.001) | **not available in TRL: subclass needed (Section 2.4)** | Paper Tab. 5 and 14: entropy adds about +2–4 points on π1, and format-reward runs are sensitive to it |
| loss aggregation | token-mean over the mini-batch (`masked_mean`) | `loss_type="dapo"` (token-level, normalized by active tokens in the global batch) | Closest match. Avoid `"grpo"` (per-sequence mean) |
| `rollout.temperature` | 0.6, top_p 1, top_k −1 | `temperature=0.6`, `top_p=1.0` | |
| `max_prompt_length` / `max_response_length` | 1024 / 3072 | `max_prompt_length=1024`, `max_completion_length=3072` | Qwen2.5-Math-1.5B context = 4096 |
| precision | FSDP with fp32 master weights, bf16 compute | load the model in fp32 + `bf16=True` | 1.5B: weights, grads and Adam state total about 24 GB fp32, which fits on one H100 alongside vLLM |
| gradient checkpointing | on | `gradient_checkpointing=True` | |
| rollout engine | vLLM, TP=2, util 0.7 | `use_vllm=True`, `vllm_mode="colocate"`, `vllm_gpu_memory_utilization≈0.3` | Single GPU, so colocate mode |
| `save_freq` | 20 | `save_steps=50`, `save_only_model=True` | Coarser, to save eval time and disk |

### 1.2 Data

- `One-Shot-RLVR/data/train/one_shot_rlvr/pi1_r128.parquet` contains 128 identical rows of π1 (ground truth `12.8`, `data_source="deepscaler"`).
- `.../dsr_sub.parquet` contains the 1209 rows of DSR-sub.
- Schema: `prompt` = `[{"role":"user","content": "<problem> Let's think step by step and output the final answer within \\boxed{}."}]`, plus `reward_model.ground_truth`.
- verl renders the prompt with `tokenizer.apply_chat_template`. For Qwen2.5-Math, the template should insert the default system prompt *"Please reason step by step, and put your final answer within \boxed{}."* **To verify in step 2.2:** TRL renders exactly the same string.

### 1.3 Reward

- For Qwen models, `main_ppo.py` switches the reward to `deepscaler.compute_score` with `use_think=False`. That function extracts the last `\boxed{…}` with `extract_answer`, then returns correct if `grade_answer_mathd(...) or grade_answer_sympy(...)` holds. The code is in `verl/verl/utils/reward_score/deepscaler.py` and `.../utils/utils.py`. It is pure Python and depends only on `pylatexenc` and `sympy`, so **we copy it verbatim.**
- **Gotcha:** verl's `NaiveRewardManager` scores `decode(prompt + response)`, not the response alone. The prompt itself contains `\boxed{}`, so a response with no box "parses" to the empty string. That is harmless for the outcome reward, because "" never matches. For a format reward it would always pay 1.
- **The format reward is not in the released code.** The paper (App. C.2.3) defines it as *"1 if the verifier can parse the final answer from model output, else 0"*. We implement it on the **completion only**, as `extract_answer(completion)` returning a non-empty string.

### 1.4 Evaluation (Qwen2.5-Eval, reused almost as-is)

- `sh/eval_all_math.sh` runs two `math_eval.py` calls, both with prompt type `qwen25-math-cot`, max_tokens 3072, seed 0, and top_p 1:
  - `aime24x8, aime25x8, amc23x8`: test set repeated 8×, **temperature 0.6** (avg@8)
  - `math500, minerva_math, olympiadbench`: **greedy (temperature 0)**
- That is 2247 prompts per checkpoint. For a 1.5B model with vLLM on one H100, this takes a few minutes.
- The paper reports the checkpoint with the **best 6-benchmark average**, plus per-benchmark bests in Tab. 9.

### 1.5 Parts of the verl diff we deliberately drop

- History-accuracy logging in `ray_trainer.py`: it only serves data selection.
- `main_generation.py` changes, `main_evaluation_all_checkpoints.py`, Megatron config, and `pg_loss_coeff`: these are ablation-only.
- The full-state-dict HF save in `fsdp_workers.py`: TRL already saves HF-format checkpoints.

---

## 2. Implementation

### 2.1 Layout (new code goes in `rlvr_trl/`; the two reference repos stay untouched)

```
rlvr_trl/
  prepare_data.py        # parquet → HF dataset {prompt, ground_truth}
  math_grader.py         # verbatim copy of verl reward_score/utils/utils.py
  rewards.py             # accuracy_reward, format_reward (TRL reward-fn signature)
  grpo_entropy.py        # GRPOTrainer subclass adding the entropy bonus
  train.py               # builds GRPOConfig from a YAML, runs the trainer
  configs/{pi1,dsr_sub,format_dsr_sub}.yaml
  eval/run_eval_ckpts.sh # loops Qwen2.5-Eval over checkpoints
  eval/aggregate.py      # metrics.json → CSV, best-avg ckpt, plots, boxed ratio
  tests/test_rewards.py
```

### 2.2 Environment (two venvs, as the paper does)

- **train**: Python 3.11, a recent `trl` (v1.x), its matching `vllm`, `transformers`, `accelerate`, `pylatexenc`, `sympy`, `mlflow`, and optionally `flash-attn`. Pin the exact versions with `uv pip freeze > requirements-train.lock` once the smoke test passes.
- **eval**: Python 3.12 (decided 2026-11-23), `vllm`, plus `Qwen2.5-Eval/evaluation/requirements.txt` (minus `flash_attn`, which vLLM does not need; pinned to `vllm==0.6.3.post1` + `transformers==4.45.2`, since vLLM 0.6.3 breaks on transformers 5; RL checkpoints get the base model's 4.x-format config/tokenizer files via `rlvr_trl/checkpoint_utils.py`) and `pip install -e latex2sympy`. This env is separate because the Qwen eval pins `sympy==1.12` and `antlr4==4.11.1`, which conflict with recent torch.
- **Check:** render one training prompt through TRL's chat-template path and assert that it matches the `qwen25-math-cot` system and user format.
- **Check:** read `generation_config.json` of Qwen2.5-Math-1.5B. If `<|im_end|>` (151645) is not an EOS token, pass `generation_kwargs={"stop_token_ids":[151645,151643]}`. Otherwise the base model keeps generating past the end of its answer, which wastes rollout time and pollutes the reward.

### 2.3 Data and rewards

- `prepare_data.py` keeps `prompt` as the conversational list and copies `reward_model["ground_truth"]` into a top-level `ground_truth` column. TRL passes extra columns to reward functions as kwargs.
- `rewards.py`:
  - `accuracy_reward(completions, ground_truth, **kw)`: the deepscaler `compute_score` logic applied to the completion text.
  - `format_reward(completions, **kw)`: 1.0 iff `extract_answer(text)` is a non-empty string.
- **Logging trick:** pass *both* functions to every run and switch between them with `reward_weights` (`[1, 0]` for outcome runs, `[0, 1]` for the format run). TRL logs each reward separately, so every run gets train-accuracy *and* boxed-ratio curves for free, and the zero-weighted function has no effect on the advantage.
- `tests/test_rewards.py` covers:
  - `\boxed{12.8}` → 1, `\boxed{12.80}` → 1, `\boxed{12.7}` → 0, no box → 0 (and format 0)
  - `\boxed{}` → format 0
  - a few DSR-sub ground truths with LaTeX fractions

### 2.4 Entropy bonus (the only real trainer change)

> **Superseded (2026-11-23):** TRL 1.18.2 implements this natively (`GRPOConfig.entropy_coef`): `loss -= coef · Σ(H·mask)/Σmask` per micro-batch ÷ grad-accum, on temperature-scaled logits. That is verl's own aggregation, so no subclass is needed. The original design is kept below for reference.

`grpo_entropy.py`: `class EntropyGRPOTrainer(GRPOTrainer)` overrides the loss computation.

- Request per-token entropies from TRL's logprob helper (`_get_per_token_logps_and_entropies(..., compute_entropy=True)`). Recent TRL versions already compute these for logging.
- Set `loss = loss − ent_coef · (entropies·mask).sum() / mask.sum()`, with `ent_coef = 0.001`. Use the same token normalization as `loss_type="dapo"`.
- Log `entropy` and `pg_loss` separately.
- The entropy is computed on temperature-scaled logits, as in verl's `_forward_micro_batch`, and TRL already scales logits by temperature for logprobs.
- These are private TRL methods, so pin the TRL version and add a one-step unit check: with `ent_coef=0`, the loss must equal the stock trainer's loss.

### 2.5 Run configs (shared defaults are in Section 1.1; only these differ)

| | E1 format | E2 π1 | E3 DSR-sub |
|---|---|---|---|
| dataset | dsr_sub | pi1_r128 | dsr_sub |
| reward_weights [acc, fmt] | [0, 1] | [1, 0] | [1, 0] |
| ent_coef | 0.001 | 0.001 | 0.001 |
| max_steps / save_steps | per Section 3 | same | same |

- Batch: `per_device_train_batch_size=16`, `gradient_accumulation_steps=16`. That gives 256 completions = **32 prompts × 8** per optimizer step, generated in one vLLM call.
- Set `seed=0`, `report_to="mlflow"` (switched from wandb on 2026-11-23). Turn in-trainer eval off and do all evaluation offline (Section 4).

---

## 3. Compute budget and shortened schedule

Rough cost per step at 32 prompts × 8 (256 completions, ~600–1000 tokens each early in training): about 30 s of vLLM generation plus 30–40 s of forward/backward and the ref forward. That is **~1–1.5 min/step**, so 500 steps take **~8–12 h per run**. The paper's batch of 128 prompts would be about 4× slower.

**Default schedule: 500 steps, checkpoints every 50 steps (10 per run).**

Why 500 steps is enough to test the claim:
- Format reward peaks early (paper Tab. 3: best MATH500 at step 260).
- π1's training accuracy saturates around step 150 (Sec. 4.1). π1 and DSR-sub are both well above the format baseline by a few hundred steps (Fig. 1).
- What we will *not* see is the late post-saturation gains (steps 1000–2000). We will state this explicitly.

**Note on the comparison basis:** each of our steps sees 4× fewer prompts than the paper's. We report results against **steps**, the paper's x-axis, and note that the matched-samples point is at step/4 on the paper's curves.

**Decision rule after the smoke test (step 5.2):** measure seconds per step. If 500 steps × 3 runs does not fit the deadline, first cut to 300 steps. Only then drop to 16 prompts × 8 per step.

Total: ~25–35 GPU-hours of training plus ~2–3 h of eval (31 checkpoint evals × ~4–5 min).

---

## 4. Evaluation pipeline

1. **Minimal patches to `Qwen2.5-Eval/evaluation/math_eval.py`**, kept as a small, documented patch:
   - Use `CUDA_VISIBLE_DEVICES=0` (TP=1).
   - Call `LLM(..., dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85)`. Saved checkpoints are fp32, and the paper's App. B.6 / Tab. 7 shows that fp32 checkpoints score about +2 avg points higher than the bf16 HF model. Evaluating everything in bf16 keeps the base model and the checkpoints comparable.
   - Remove `sorted(outputs, key=lambda x: int(x.request_id))`. `LLM.generate` already returns outputs in input order, and newer vLLM request IDs are not ints.
   - Always pass `stop_token_ids=[151645,151643]`, not only when `"qwen2"` appears in the path.
   - Otherwise keep the settings identical: prompt template, temperatures, seed 0, top_p 1, 3072 tokens, and the x8 datasets.
2. **`run_eval_ckpts.sh`**: for each `checkpoint-{50..500}` in a run, call `sh/eval_all_math.sh qwen25-math-cot <ckpt> 3072 <out>`. The script already skips checkpoints that have finished, so a sweep can be resumed.
3. **E0 runs first**: evaluate `Qwen/Qwen2.5-Math-1.5B` directly. **Gate:** the 6-benchmark average must be within about 1–1.5 points of 17.6 (MATH500 ≈ 36). This validates the eval environment before any GPU time goes to training.
4. **`aggregate.py`**:
   - Parse each `*metrics.json` into a long CSV (run, step, benchmark, acc).
   - Compute the 6-benchmark average.
   - Report the **best-avg checkpoint** (paper protocol) **and the final checkpoint** (selecting the best checkpoint on the test set is optimistic, so the final one keeps us honest).
   - Plot MATH500 and the average vs. step for E1–E3 on one figure (our Fig. 1).
   - Compute the `\boxed{}` ratio from the saved outputs (our Tab. 14 column). This shows how much of the gain is format correction.

---

## 5. Execution order and milestones

1. **Envs and unit tests.** Reward tests pass, the chat-template render matches, and the stop tokens are checked.
2. **E0 base eval.** This is the eval-env gate from Section 4.3.
3. **Smoke test.** Run E2 (π1) for 10 steps with `save_steps=5`. Expect:
   - reward/accuracy > 0 at step 1 (the base model gets π1 right ~6% of the time, so roughly 16 of 256 samples)
   - KL ≈ 0 at the start
   - completion lengths not all 3072
   - no OOM
   - Also evaluate one saved checkpoint end to end. Then fix the schedule using the Section 3 rule.
4. **E2: π1 run (the headline result).** Watch the train accuracy reach ~100% by roughly step 150–200 (Paper Fig. 2).
5. **E3: DSR-sub run.**
6. **E1: format-reward run.**
7. **Checkpoint evals** run between and after training runs, then aggregation, figures, and the report table.

Order rationale: E0 validates eval for free. E2 is the claim being tested. E3 and E1 are its two reference points.

---

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| TRL's private method names change, breaking the entropy subclass | Pin the TRL version and run the ent_coef=0 equivalence check. Fallback: override `compute_loss` entirely |
| Colocated vLLM and training OOM | Lower `vllm_gpu_memory_utilization`, enable vLLM sleep mode, lower `per_device_train_batch_size` and raise grad-accum to keep 256 completions/step |
| Base model does not stop at `<|im_end|>` | Explicit stop_token_ids (Section 2.2). Monitor TRL's clipped/truncated-completion ratio |
| Eval-env dependency conflicts (sympy/antlr) | Separate eval venv. If needed, try unpinned sympy and re-check the E0 gate |
| Base eval does not match 17.6 | Check bf16 vs fp32, the prompt template and the stop tokens before training anything |
| Shortened schedule leaves π1 below DSR-sub | Expected to some degree. Report it at matched steps and compare with the paper's curve at the same step |
| Single seed | Acknowledge it as a limitation. The paper also uses a single seed |

---

## 7. Deliverables

- A Tab. 8-style table: E0–E3 × 6 benchmarks + Avg, with the best-avg step and the final step, next to the paper's numbers.
- Curves: MATH500 and the 6-benchmark average vs. step; train accuracy, boxed ratio, entropy and response length vs. step (from `trainer_state.json` log_history).
- All of the above, plus per-benchmark bests and the π1 matched-step comparison with paper Tab. 15, are produced by `python -m rlvr_trl.eval.aggregate` into `reports/` (implemented 2026-11-24; see `rlvr_trl/README.md` "Report").
- A list of deviations from the paper: batch 32 vs 128, 500 vs 2000 steps, TRL vs verl loss details, bf16 eval, and the format reward on the completion only.
