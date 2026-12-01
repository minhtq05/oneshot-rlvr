# Presentation outline (draft): Reproducing 1-shot RLVR on one GPU

Target: about 15 minutes, 14 main slides and 4 backup slides. Every figure named below is already in `reports/`.
Items marked **[E1]** need the format-reward run. If E1 doesn't finish in time, use the "without E1" wording given on those slides.

---

## Part 1: Motivation and the paper (3 slides, about 3 min)

### Slide 1: Title
- *Reproducing "Reinforcement Learning for Reasoning in LLMs with One Training Example" (Wang et al., NeurIPS 2025) on a single H100*
- Quang Minh Tran, Myat Phone Thant Kyaw (USF NLP, Fall 2026)

### Slide 2: How much data does RLVR need?
- RLVR is RL with a binary, rule-checked reward (1 if the final `\boxed{}` answer matches the label, else 0). It is a key ingredient of reasoning models such as DeepSeek-R1.
- Most RLVR work improves the *algorithm*. This paper asks about the *data*: how small can the training set get?
- The paper's answer: **one example.** It is trained with GRPO, repeated across the whole batch.
- **Speaker note:** frame it as a surprising claim worth checking, because Qwen2.5-Math is known to be sensitive to prompt and format. Some of the gain could be the model learning to write `\boxed{}`.

### Slide 3: The paper's claims (what we set out to test)
- On Qwen2.5-Math-1.5B, 1-shot RLVR with example π1 raises MATH500 from 36.0 to 72.8 and the 6-benchmark average from 17.6 to 35.0. Training on the 1.2k-example DSR-sub set reaches 73.6 and 35.9, almost the same. (Tab. 8)
- **Post-saturation generalization:** train accuracy on π1 reaches about 100% before step 100, and test accuracy keeps rising for more than 1000 steps. (Fig. 2)
- The gain is not only format: a format-only reward reaches 28.7 average, versus 35.0 for π1. (Tab. 14)
- **Visual:** show π1 itself (paper Tab. 2), the wind-pressure problem with label 12.8. The base model already gets it right 6.3% of the time, so it's a not-so-hard problem.

---

## Part 2: What we did (3 slides, about 3 min)

### Slide 4: Scope (proposal vs. what we ran)
| # | Run | Data | Reward | Status |
|---|---|---|---|---|
| E0 | Base model eval | none | none | done |
| E1 | Format-reward baseline | DSR-sub (1209) | 1 if a `\boxed{}` answer parses | **[E1] pending** |
| E2 | 1-shot RLVR | π1 ×128 copies | outcome 0/1 | done, 500 steps |
| E3 | Full-set RLVR | DSR-sub (1209) | outcome 0/1 | done, 500 steps |
- Dropped from the proposal for time and compute: π13 and {π1, π13}, Llama-3.2-3B, the loss ablation, ARC, and the proxy-score extension. Say this up front.
- Success criterion from the proposal: ordering **E3 ≈ E2 > E1 > E0** at matched steps, with absolute numbers "in the right range".

### Slide 5: Reimplementation (verl on 8 GPUs → TRL + vLLM on 1 H100)
- GRPO with 8 rollouts per prompt, temperature 0.6, lr 1e-6 constant, KL β = 0.001, entropy bonus 0.001, max 3072 response tokens. These match the paper's scripts.
- vLLM is colocated on the same GPU for rollouts. One optimizer step per rollout batch (fully on-policy, as in verl).
- Reward grader copied verbatim from verl's `deepscaler.compute_score`. We have 29 unit tests, including equivalence with verl.
- Evaluation uses the paper's own Qwen2.5-Math eval harness. It covers 6 benchmarks: MATH500, Minerva and OlympiadBench are greedy; AIME24, AIME25 and AMC23 are avg@8 at T = 0.6.
- **Sanity gate passed:** our base-model eval gives **17.5 avg and 35.8 MATH500**, against the paper's 17.6 and 36.0. The eval pipeline reproduces.

### Slide 6: Deviations we had to make (and their expected effect)
| | Paper | Ours | Expected effect |
|---|---|---|---|
| Batch | 128 prompts × 8 | 32 prompts × 8 | 4× less data per step |
| Length | 2000 steps (best π1 checkpoint at step 1540) | 500 steps | no late-training gains |
| Total prompts seen (π1) | ≈ 197k by its best checkpoint | 16k | **about 12× less training** |
| Eval precision | fp32 checkpoints | bf16 | paper Tab. 7: fp32 scores about +2 avg higher |
| PG loss aggregation | token-mean per micro-batch | token-mean per batch (`dapo`) | minor |
- Compute: **π1 took 4.3 GPU-h and DSR-sub took 9.5 GPU-h**, plus about 3 h of eval.
- **Speaker note:** the absolute numbers will be lower than the paper's. The fair comparison is at matched steps and in the method ordering.

---

## Part 3: Results (4 slides, about 5 min)

### Slide 7: Headline table
| Run | MATH500 | AIME24 | AMC23 | Minerva | Olympiad | AIME25 | **Avg** |
|---|---|---|---|---|---|---|---|
| E0 base (ours / paper) | 35.8 / 36.0 | 5.4 / 6.7 | 29.1 / 28.1 | 8.1 / 8.1 | 23.4 / 22.2 | 3.3 / 4.6 | **17.5 / 17.6** |
| E1 format (paper only) | 65.0 | 8.3 | 45.9 | 17.6 | 29.9 | 5.4 | **28.7** |
| E2 1-shot π1 (ours / paper) | 67.0 / 72.8 | 8.8 / 15.4 | 41.2 / 51.6 | 17.3 / 29.8 | 31.1 / 33.5 | 5.4 / 7.1 | **28.5 / 35.0** |
| E3 DSR-sub (ours / paper) | 68.0 / 73.6 | 10.4 / 17.1 | 49.7 / 50.6 | 22.8 / 32.4 | 31.6 / 33.6 | 4.6 / 8.3 | **31.2 / 35.9** |
- **Visual:** `results_summary.png` (dumbbell chart: ours vs. the paper).
- Our best-average checkpoint is the final one (step 500) in both runs, so the scores were still rising when training stopped. Selecting the best checkpoint on the test set therefore added no optimism.

### Slide 8: One example gets most of the way
- Gain over the base model on the 6-benchmark average: **π1 +11.0** vs. **DSR-sub +13.7**. One example recovers **80% of the full-set gain**; in the paper it recovers 95%.
- On MATH500 the two are tied: +31.2 vs. +32.2. With 500 questions the standard error is about 2.1 points, so a 1.0-point gap is noise.
- The gap is concentrated in **AMC23 (−8.4)** and **Minerva (−5.5)**. AIME24 and AIME25 differences are within noise, since one AIME question is worth 3.3 points.
- **Visual:** `eval_benchmarks.png` (6-panel per-benchmark curves).

### Slide 9: Learning curves at matched steps
- **Visual:** `eval_curves.png` (MATH500, average and `\boxed{}` ratio vs. step, with the paper's π1 points overlaid).
- Through step 100, π1 and DSR-sub are **indistinguishable**: average gaps of −0.3 at step 50 and +0.3 at step 100. The gap opens after step 150 and holds at about 3 points.
- The paper's π1 is much faster per step: 69.8 MATH500 at step 60, against our 51.4 at step 50. That fits the 4× smaller batch, since the paper sees π1 1024 times per step and we see it 256 times.
- At matched *samples*, our step 500 ≈ paper step 125, where the paper is at about 70 MATH500 vs. our 67.0. Most of this gap is consistent with the bf16 vs. fp32 effect.

### Slide 10: Post-saturation generalization reproduces
- **Visual:** `post_saturation.png` (train accuracy vs. test average for each run).
- π1 train accuracy passes **95% at step 45** and stays at about 99.9%. The test average then keeps climbing, from **22.8 to 28.5 (+5.7)** over the next 450 steps.
- DSR-sub train accuracy never saturates (32% → 45%). This is the same contrast as paper Fig. 2.
- **Takeaway:** this qualitative phenomenon reproduces clearly, even in our short run.

---

## Part 4: Analysis (3 slides, about 3 min)

### Slide 11: Is it just learning to write `\boxed{}`?
- `\boxed{}` ratio on MATH500: base 60%, then **π1 96% and DSR-sub 96%**. Format correction is a large part of the gain (rightmost panel of `eval_curves.png`).
- Rough check beyond format: **accuracy ÷ boxed ratio** on MATH500 rises from **59.5% (base) to 69.9% (π1) and 70.5% (DSR-sub)**. Responses that do produce a boxed answer are right more often after training.
  - Caveat: the eval also accepts some unboxed answers, so this is only an indicator, not a clean split.
- **[E1]** With E1: compare E2 against our own format-only run at matched steps. That is the clean test of "beyond format".
- **Without E1, say honestly:** our π1 (28.5 at step 500, bf16) is level with the *paper's* format-reward baseline (28.7 at its best checkpoint, fp32). We **cannot yet claim** that 1-shot beats format-only in our setting.

### Slide 12: What drives learning after saturation?
- Once every rollout for π1 is correct, GRPO's group-normalized advantage is **exactly zero**, which means no policy-gradient signal.
- From our logs, after step 100: **58% of steps had all 256 rollouts correct**. The average was **0.6 wrong rollouts per step**.
- So for most post-saturation steps the only gradients come from the **entropy bonus and KL term**. The few steps with a failed rollout give a sparse policy-gradient signal.
- Matching evidence: π1's policy entropy falls 0.095 → 0.061 (around step 180), then **rises again to 0.071** while the test average keeps improving (`training_curves.png`, entropy panel).
- Connection to the paper: Tab. 5 credits the policy gradient as the main driver, with entropy adding more. Entropy alone reaches 63.4 MATH500. Our data suggest the entropy bonus may matter more *after* saturation. An ablation would test this (future work).

### Slide 13: Training dynamics
- **Visual:** `training_curves.png` (6 panels).
- Response length goes **down** in both runs: π1 652 → 486 tokens, DSR-sub 941 → 829. Truncation at 3072 tokens drops to about 0 for π1.
  - Side effect: π1 steps got ~3× faster, from about 59 s to 22 s per step.
- KL to the reference model stays small: about 1e-2 for π1 and 4e-3 for DSR-sub. π1 drifts *further* from the base model despite training on one problem.
- Stability: DSR-sub had a one-step KL spike to 335 at step 479, from an unclamped k3 estimator (verl clamps it). Training recovered with no drop in eval.

---

## Part 5: Wrap-up (1 slide, about 1 min)

### Slide 14: Conclusions, limitations, next steps
**Verdict against our success criterion**
- ✅ Eval pipeline reproduces the base model (17.5 vs. 17.6).
- ✅ 1-shot RLVR works: +11.0 avg and +31.2 MATH500 from a single example, 80% of the full-set gain at half the GPU time.
- ✅ Post-saturation generalization reproduces (+5.7 avg after train accuracy saturates).
- ⚠️ "1-shot ≈ full-set" holds on MATH500 and early in training, but at 500 steps π1 trails by 2.7 avg. The paper's own curves close this gap later (best π1 checkpoint at step 1540).
- ⚠️ Absolute numbers are 5–7 points below the paper's. This is explained mostly by about 12× fewer training samples and bf16 evaluation.
- ❓ / **[E1]** "Beyond format correction" is not yet established by our own runs.

**Limitations:** one seed per run, a shortened schedule, one example (π1) only, and best-checkpoint selection on the test set (although our best checkpoint is the final one).

**Next steps:** E1 format baseline; longer π1 run (1500+ steps); entropy/PG ablation for the post-saturation phase; the proposal's training-free proxy score p(1−p) for choosing the example.

---

## Backup slides (for Q&A)

- **B1: π1 at matched steps vs. paper Tab. 15.** Use `matched_step_pi1.csv`: step 0, 35.8 vs. 36.0; step 50/60, 51.4 vs. 69.8; step 500, 67.0 vs. 70.4. Boxed ratios are 60%, 79% vs. 97%, and 96% vs. 97%.
- **B2: Best score per benchmark.** Use `per_benchmark_best.csv`. AIME peaks (π1 10.8 at step 100, DSR-sub 15.0 at step 450) are noisy and fall back later, so don't over-read them.
- **B3: Full deviation table.** From `rlvr_trl/README.md` §3: unclamped KL, completion-only reward input, grader timeout, eval-harness patches.
- **B4: Why we didn't do the extension.** The proposal's proxy score s = p(1−p) would rank π1 low, because the base model gets it right only 6.3% of the time. That makes it an interesting test, but it needs 2–3 more 1-shot runs that we couldn't afford.

---

## Figures checklist
| Slide | File |
|---|---|
| 7 | `reports/results_summary.png` |
| 8 | `reports/eval_benchmarks.png` |
| 9 | `reports/eval_curves.png` |
| 10 | `reports/post_saturation.png` |
| 12–13 | `reports/training_curves.png` (crop the entropy panel for slide 12) |
| 3 | paper Tab. 2 (π1 text) and Fig. 2, screenshotted from `paper.pdf` |
| missing | reflection-word counts (paper Fig. 4). `aggregate.py` can make `reflection_words.png`, but it needs the eval jsonl on the H100. Add it to slide 13 if you regenerate. |
