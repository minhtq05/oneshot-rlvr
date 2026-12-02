# 1-shot RLVR reproduction: results (Qwen2.5-Math-1.5B)

## Main results (paper Tab. 8 format)

| Run | Checkpoint | Step | MATH500 | AIME24 | AMC23 | Minerva | Olympiad | AIME25 | Avg | \boxed{} % MATH500 | \boxed{} % avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 base model | base model | 0 | 35.8 | 5.4 | 29.1 | 8.1 | 23.4 | 3.3 | 17.5 | 60.2 | 73.0 |
| E0 base model | paper (Tab. 8/14) | – | 36.0 | 6.7 | 28.1 | 8.1 | 22.2 | 4.6 | 17.6 | 60 | 72 |
| E1 format reward (DSR-sub) | best-avg | 500 | 64.6 | 8.8 | 45.9 | 18.0 | 28.7 | 3.8 | 28.3 | 97.8 | 96.1 |
| E1 format reward (DSR-sub) | final | 500 | 64.6 | 8.8 | 45.9 | 18.0 | 28.7 | 3.8 | 28.3 | 97.8 | 96.1 |
| E1 format reward (DSR-sub) | paper (Tab. 8/14) | best of 2000 | 65.0 | 8.3 | 45.9 | 17.6 | 29.9 | 5.4 | 28.7 | 94 | 91 |
| E2 1-shot RLVR {π1} | best-avg | 500 | 67.0 | 8.8 | 41.2 | 17.3 | 31.1 | 5.4 | 28.5 | 95.8 | 89.3 |
| E2 1-shot RLVR {π1} | final | 500 | 67.0 | 8.8 | 41.2 | 17.3 | 31.1 | 5.4 | 28.5 | 95.8 | 89.3 |
| E2 1-shot RLVR {π1} | paper (Tab. 8/14) | best of 2000 | 72.8 | 15.4 | 51.6 | 29.8 | 33.5 | 7.1 | 35.0 | 97 | 93 |
| E3 full-set RLVR (DSR-sub) | best-avg | 500 | 68.0 | 10.4 | 49.7 | 22.8 | 31.6 | 4.6 | 31.2 | 96.4 | 91.7 |
| E3 full-set RLVR (DSR-sub) | final | 500 | 68.0 | 10.4 | 49.7 | 22.8 | 31.6 | 4.6 | 31.2 | 96.4 | 91.7 |
| E3 full-set RLVR (DSR-sub) | paper (Tab. 8/14) | best of 2000 | 73.6 | 17.1 | 50.6 | 32.4 | 33.6 | 8.3 | 35.9 | 100 | 99 |
| X1 {π1}, random reward + clip | best-avg | 450 | 43.8 | 6.2 | 34.7 | 8.1 | 26.2 | 4.6 | 20.6 | 68.4 | 76.9 |
| X1 {π1}, random reward + clip | final | 500 | 43.0 | 5.0 | 37.5 | 8.5 | 24.7 | 3.8 | 20.4 | 68.4 | 78.1 |

## Best score per benchmark (ours, paper Tab. 9 style)

| Run | MATH500 | AIME24 | AMC23 | Minerva | Olympiad | AIME25 | Avg |
|---|---|---|---|---|---|---|---|
| E1 format reward (DSR-sub) | 64.6 (step 500) | 9.6 (step 350) | 45.9 (step 500) | 18.0 (step 500) | 29.6 (step 300) | 5.0 (step 400) | 28.3 (step 500) |
| E2 1-shot RLVR {π1} | 67.0 (step 500) | 10.8 (step 100) | 43.8 (step 350) | 17.3 (step 500) | 31.1 (step 500) | 6.7 (step 100) | 28.5 (step 500) |
| E3 full-set RLVR (DSR-sub) | 69.8 (step 250) | 15.0 (step 450) | 49.7 (step 500) | 22.8 (step 500) | 31.7 (step 400) | 7.5 (step 400) | 31.2 (step 500) |
| X1 {π1}, random reward + clip | 43.8 (step 450) | 7.5 (step 150) | 37.5 (step 500) | 10.3 (step 350) | 26.4 (step 400) | 5.8 (step 400) | 20.6 (step 450) |

## 1-shot π1 at matched training steps vs. paper Tab. 15 (MATH500)

| Paper step | Paper MATH500 | Paper \boxed{} % | Our step | Our MATH500 | Our \boxed{} % |
|---|---|---|---|---|---|
| 0 | 36.0 | 59.6 | 0 | 35.8 | 60.2 |
| 20 | 53.8 | 83.6 | – | – | – |
| 60 | 69.8 | 97.4 | 50 | 51.4 | 79.4 |
| 500 | 70.4 | 96.6 | 500 | 67.0 | 95.8 |

## Training dynamics

| Run | Steps | Optimized reward | Reward (first 10 steps) | Reward (last 10 steps) | First step with 10-step mean ≥ 0.95 | Entropy first→last | Response length first→last | Seconds/step | GPU hours | PPO clip binds, reused-batch steps (% tokens) |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 format reward (DSR-sub) | 500 | train_boxed_ratio | 0.938 | 0.995 | 50 | 0.108 → 0.138 | 950 → 735 | 68 | 9.4 | – (on-policy) |
| E2 1-shot RLVR {π1} | 500 | train_accuracy | 0.110 | 0.999 | 45 | 0.095 → 0.071 | 652 → 486 | 31 | 4.3 | – (on-policy) |
| E3 full-set RLVR (DSR-sub) | 500 | train_accuracy | 0.320 | 0.445 | never | 0.109 → 0.105 | 941 → 829 | 68 | 9.5 | – (on-policy) |
| X1 {π1}, random reward + clip | 500 | train_random_reward | 0.495 | 0.496 | never | 0.094 → 0.013 | 660 → 625 | 68 | 9.4 | 0.05 |

## Post-saturation generalization (paper Sec. 3.2.2 / Fig. 2)

| Run | Train acc ≥ 95% at step | Checkpoint after saturation | MATH500 there | Avg there | Final step | MATH500 final | Avg final | Avg gain after saturation |
|---|---|---|---|---|---|---|---|---|
| E2 1-shot RLVR {π1} | 45 | 50 | 51.4 | 22.8 | 500 | 67.0 | 28.5 | +5.7 |
| E3 full-set RLVR (DSR-sub) | never | – | – | – | 500 | 68.0 | 31.2 | – |

**Notes**
- *Best-avg* picks the checkpoint by its score on the test benchmarks themselves (the paper's protocol), so it is
  optimistic; the *final* checkpoint is the unbiased number.
- Paper rows are the best-avg checkpoint of a 2000-step run with 128 prompts × 8 samples per step; ours use
  fewer steps with 32 prompts × 8 samples per step. Compare at matched steps (the π1 table, from paper Tab. 15);
  for π1 every prompt in a batch is the same example, so the step count is the natural axis.
- 6-benchmark average = MATH500, AIME24, AMC23, Minerva, OlympiadBench, AIME25 (AIME/AMC: avg@8 at T=0.6; others
  greedy). All models are evaluated in bf16; the paper evaluated fp32 checkpoints (≈ +2 avg in its Tab. 7).
- \boxed{} % = share of evaluation responses that contain a `\boxed{}` answer. It separates format fixing from
  reasoning gains (paper Tab. 14/15).
- Noise: one binomial standard error is ≈ 2 points on MATH500, ≈ 4–8 on AIME24/AIME25/AMC23 (30–40 problems)
  and ≈ 1.8 on the 6-benchmark average, so single-checkpoint gaps below ~2 avg points are within noise; trends
  across several checkpoints are more reliable.
- Single seed (seed 0), as in the paper. Full list of deviations: `rlvr_trl/README.md` § 3.
