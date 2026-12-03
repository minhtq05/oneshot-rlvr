# Presentation outline: Reproducing 1-shot RLVR on one GPU

Structure follows `reports/slides_outline.md`: 10 main slides (about 12–15 min) plus backup slides for Q&A.
All runs are finished (E0–E3 and the extension X1). Every number below comes from `reports/` (`summary.md` and the CSVs).
Paper numbers come from `paper.pdf`, Tab. 8 unless another table is named. Every figure named here is already in `reports/`.

**Run names used throughout**
| ID | Run | Train data | Reward |
|---|---|---|---|
| E0 | Base model (Qwen2.5-Math-1.5B), no training | – | – |
| E1 | Format-reward baseline | DSR-sub (1209) | 1 if a `\boxed{}` answer parses, else 0 |
| E2 | 1-shot RLVR | π1 × 128 copies | outcome: 1 if the answer matches 12.8, else 0 |
| E3 | Full-set RLVR | DSR-sub (1209) | outcome |
| X1 | Extension: spurious reward + active clip | π1 × 128 copies | random Bernoulli(0.5), independent of the answer |

---

## Slide 1: Title
- *Reproducing "Reinforcement Learning for Reasoning in Large Language Models with One Training Example" (Wang et al., NeurIPS 2025) on a single H100*
- Subtitle: *plus an extension: can a random reward do the same?*
- Quang Minh Tran, Myat Phone Thant Kyaw (USF, NLP, Fall 2026)

---

## Slide 2: The paper and why it's novel
**Context**
- RLVR (RL with verifiable rewards) trains an LLM with a rule-checked 0/1 reward: 1 if the final `\boxed{}` answer matches the label. It is a key ingredient of reasoning models such as DeepSeek-R1.
- Most RLVR work improves the *algorithm* (PPO, GRPO and variants). The *data* side is underexplored. The closest prior work (LIMR) cut the training set 6×.

**The paper's question:** how far can the RLVR training set shrink before performance drops?

**Answer: one example.** On Qwen2.5-Math-1.5B, GRPO on a single problem (π1):
- MATH500 rises from 36.0 to 72.8, and the 6-benchmark average from 17.6 to 35.0.
- That nearly matches training on the 1.2k-example DSR-sub set (73.6 and 35.9).
- It also beats a format-only reward baseline (28.7 average), so the gain is not only learning to write `\boxed{}`.

**Why it's novel and surprising**
- It goes from "less data" to *a single example*, which suggests the base model already has the reasoning skill and RL mostly elicits it.
- **Post-saturation generalization:** train accuracy on π1 reaches about 100% before step 100, yet test accuracy keeps rising for more than 1000 steps. Overfitting only shows up after about 1.4k steps.
- Other findings: training on one example improves other math categories (cross-category generalization). Self-reflection words appear more often late in training. Ablations show the policy-gradient loss drives the gain (unlike "grokking"), and an entropy bonus helps.
- **Visual:** paper Fig. 1 (bar chart: base vs. format vs. π1 vs. DSR-sub).
- **Speaker note:** the abstract quotes 73.6 / 35.7 for π1. We use Tab. 8 (72.8 / 35.0), the best-average checkpoint, because that is the protocol we can match. Qwen2.5-Math is known to be sensitive to prompt and format, which is why the format baseline matters.

---

## Slide 3: Methodology (1): the training pipeline
**Visual:** a loop diagram (draw it):
`prompt → policy samples 8 responses (vLLM, T = 0.6) → verifier grades each (0/1) → group-normalized advantage → GRPO loss → update policy`
- **Verifier:** extract the last `\boxed{…}` in the response and check math equivalence with the label (string and sympy checks). It is rule-based, with no reward model.
- **Advantage (GRPO):** A = (r − mean of the 8 rewards) / std of the 8. A response is rewarded only *relative to its siblings*.
  - Consequence: if all 8 rollouts are correct (or all wrong), every A = 0 and the **policy gradient vanishes**. This matters on slide 6.
- **Loss** = clipped policy-gradient term + β·KL to the base model (β = 0.001) − α·entropy (α = 0.001, an entropy *bonus* that encourages exploration).
- **Evaluation:** the paper's own Qwen2.5-Math eval harness on 6 benchmarks. MATH500, Minerva and OlympiadBench are greedy. AIME24, AIME25 and AMC23 have only 30–40 problems, so they are run 8× at T = 0.6 (avg@8). We report the 6-benchmark average.
- **Speaker note:** the paper takes one optimizer step per rollout batch, so training is fully on-policy and the PPO clip never binds. This detail sets up the extension on slide 8.

---

## Slide 4: Methodology (2): the data
- **DSR-sub:** 1209 problems sampled at random from DeepScaleR-Preview. It is both the full-set baseline and the pool π1 comes from.
- **How π1 was chosen (historical variance score):** train RLVR on all of DSR-sub for 500 steps. Record each example's training accuracy per epoch, and rank the examples by the *variance* of that accuracy. π1 is the top-ranked example.
  - We **reuse the paper's released π1**. We did not redo the selection run.
- **π1 itself** (paper Tab. 2). **Visual:** show the problem text.
  > Wind pressure P varies jointly as sail area A and the cube of wind velocity V. At 8 mph, the pressure on 2 ft² is 4 lb. Find V when the pressure on 4 ft² is 32 lb. (label: **12.8**)
  - It is a not-so-hard algebra problem: V = ∛2048 ≈ 12.70. The base model already gets every step but the cube root right. In 128 samples it answers 12.7 or 12.70 57.8% of the time and the label 12.8 only 6.3% of the time.
  - Fun fact: the label is slightly wrong (∛2048 ≈ 12.699), and RLVR still works with it.
- **Training sets:** π1 is copied 128 times so a batch can be filled with it (the verl dataloader needs at least one batch of rows). E1 and E3 use all 1209 DSR-sub problems.
- **Format baseline (E1):** same data as E3, but the reward only checks that an answer *parses*. Its correctness is ignored. This separates "learned the format" from "learned to reason".
- **Test sets:** MATH500 (500), Minerva (272), OlympiadBench (675), AIME24 (30), AIME25 (30), AMC23 (40). That is 2247 generations per checkpoint.

---

## Slide 5: Reproduced results (1): the main comparison
**Figures (pick 2–3):**
1. `results_summary.png`: ours vs. the paper for every run (MATH500 and average).
2. `eval_curves.png`: MATH500, average and `\boxed{}` ratio vs. training step, with the paper's π1 points overlaid.
3. Optional compact table:

| Run | MATH500 (ours / paper) | 6-bench avg (ours / paper) |
|---|---|---|
| E0 base | 35.8 / 36.0 | **17.5 / 17.6** |
| E1 format reward | 64.6 / 65.0 | **28.3 / 28.7** |
| E2 1-shot π1 | 67.0 / 72.8 | **28.5 / 35.0** |
| E3 full DSR-sub | 68.0 / 73.6 | **31.2 / 35.9** |

(Ours: step 500, which is also the best-average checkpoint for all three trained runs. Paper: best-average checkpoint of a 2000-step run.)

**Talking points**
- **Base model and format baseline match the paper** (within 0.4 avg), so the eval pipeline and the format reward reproduce.
- **1-shot RLVR works:** one example gives **+11.0 avg and +31.2 MATH500**. DSR-sub gives +13.7 and +32.2. So π1 recovers **80% of the full-set gain** (95% in the paper).
- **π1 ≈ DSR-sub early, then a gap:** the two are tied through step 100 (DSR-sub minus π1 = −0.3 avg at step 50, +0.3 at step 100). After step 150 DSR-sub pulls ahead by about 3 avg points. The gap sits mostly in AMC23 (−8.4) and Minerva (−5.5). On MATH500 the two are within noise (1.0 point; 1 SE ≈ 2.1).
- **1-shot vs. format is NOT clearly separated at 500 steps:** 28.5 vs. 28.3 avg (+0.2). π1 is ahead at 9 of 10 checkpoints, but only by 0.2–1.4 avg, which is within noise (1 SE ≈ 1.8 avg). The paper's 6.3-point gap does not reproduce in our window.
- **Speaker note:** the format baseline alone recovers 79% of the full-set gain. That is about the same as π1, so most of what we measure at 500 steps is format correction (see slide 6).

---

## Slide 6: Reproduced results (2): format, post-saturation and training dynamics
**Figures (pick 2–3):**
1. `post_saturation.png`: train accuracy vs. test average, π1 and DSR-sub side by side (our version of paper Fig. 2).
2. `training_curves.png`: crop to the entropy and response-length panels (or show all 6).
3. `reflection_words.png`: share of eval responses with "rethink / recheck / recalculate" (paper Fig. 4).

**Talking points**
- **Post-saturation generalization reproduces.** π1 train accuracy passes 95% at **step 45** and stays at about 99.9%. The test average then keeps climbing from **22.8 to 28.5 (+5.7)** over the next 450 steps. DSR-sub train accuracy never saturates (32% → 45%), which is the same contrast as paper Fig. 2.
- **How does π1 keep learning once it is solved?** After step 100, **58% of steps had all 256 rollouts correct**, about 0.6 wrong rollouts per step on average. On those steps the advantage is exactly 0, so the only gradients come from the **entropy bonus and the KL term**. Matching that, π1's entropy falls 0.095 → 0.061 (around step 180), then **rises back to 0.071** while test accuracy keeps improving. Hypothesis: the entropy bonus matters more after saturation (paper Tab. 5: entropy helps, and entropy alone reaches 63.4 MATH500).
- **A large share of the gain is format.** The MATH500 `\boxed{}` ratio goes from 60% (base) to 96% (π1, DSR-sub) and 98% (format). A rough check beyond format is accuracy ÷ boxed ratio on MATH500: base 59.5%, format 66.1%, **π1 69.9%, DSR-sub 70.5%**. Outcome-reward runs are right more often *when* they answer, which hints at a non-format gain, but it is small at 500 steps. (Caveat: the eval also accepts some unboxed answers, so this is only an indicator.)
- **Training dynamics:**
  - Response length *drops*: π1 652 → 486 tokens, DSR-sub 941 → 829, format 950 → 735. π1 steps got faster as a result, about 60 s → 25 s.
  - KL to the base model stays small (π1 ≈ 0.015, DSR-sub ≈ 0.004). π1 drifts *further* from the base model despite seeing one problem.
  - DSR-sub had a one-step KL spike to 335 at step 479, from our unclamped k3 estimator (verl clamps it). Training recovered with no drop in eval.
- **Self-reflection increase: not observed in 500 steps.** Reflection words appear in about 1.4% of base responses, 1.3% for π1 at step 500, 1.6% for DSR-sub, and 0.7% for format, which *halves* it. The paper's rise for π1 starts after about 1250 steps, past our window. Counts are small (about 30 of 2247 responses), so only the format drop is clear.

---

## Slide 7: Setup and hardware
**Hardware and software**
- **1× NVIDIA H100**, versus the paper's 8-GPU verl setup.
- Reimplemented in **TRL 1.18.2 + vLLM**. vLLM is colocated on the same GPU for rollouts, and the paper's verl code is not used.
- Reward grader copied verbatim from verl's `deepscaler.compute_score`. 29 unit tests, including equivalence with verl.
- **Sanity gate before any training:** the base-model eval gives 17.5 avg and 35.8 MATH500 against the paper's 17.6 and 36.0.

**Hyperparameters kept from the paper:** GRPO, 8 rollouts per prompt, T = 0.6, lr 1e-6 constant, KL β = 0.001, entropy bonus 0.001, weight decay 0.01, max response 3072 tokens, one optimizer step per rollout (on-policy), seed 0.

**Deviations (forced by compute) and their expected effect**
| | Paper | Ours | Effect |
|---|---|---|---|
| Batch | 128 prompts × 8 | 32 prompts × 8 | 4× fewer samples per step |
| Length | 2000 steps (best π1 checkpoint at step 1540) | 500 steps | no late-training gains |
| Samples seen (π1) | ≈ 197k by its best checkpoint | 16k | **about 12× less training** |
| Eval precision | fp32 checkpoints | bf16 | paper Tab. 7: fp32 ≈ +2 avg |
| PG loss aggregation | token-mean per micro-batch | token-mean per batch (TRL `dapo`) | minor |
| KL estimator | k3, clamped ±10 | k3, unclamped | caused the one-step spike in E3 |

**Compute cost**
| Run | GPU-hours | s/step |
|---|---|---|
| E1 format | 9.4 | 68 |
| E2 π1 | **4.3** | 31 |
| E3 DSR-sub | 9.5 | 68 |
| X1 extension | 9.4 | 68 |
- About **33 GPU-h of training** in total, plus evaluation of 41 checkpoints (10 per run plus the base model).
- **Speaker note: why our absolute numbers are lower.** Per step, the paper's π1 is much faster: 69.8 MATH500 at step 60 vs. our 51.4 at step 50, because it sees π1 1024 times per step and we see it 256 times. At matched *samples*, our step 500 ≈ paper step 125, where the paper is at about 70 MATH500 vs. our 67.0. The bf16 vs. fp32 effect accounts for much of the rest.

---

## Slide 8: Extension plan (X1): a spurious reward with an active clip
**Motivation**
- Our own E1 result shows a reward that knows nothing about correctness already gets as far as π1 at 500 steps.
- Shao et al. (2025), *"Spurious Rewards: Rethinking Training Signals in RLVR"*, push this further. On Qwen2.5-Math, GRPO with a **random** reward still raises MATH500 a lot (Qwen2.5-Math-7B: +21.4 points with random reward vs. +29.1 with the true reward, per their abstract **[verify the exact figure before presenting]**). They trace it to the **PPO clipping bias**.
- **Question:** does a reward with zero information about correctness also improve the model in the *1-shot* π1 setting?

**Why the clip matters**
- With one optimizer step per rollout (the paper's setup and our E2), the importance ratio is exactly 1 and the clip never acts. A random reward then gives a policy gradient that is zero in expectation, so nothing should be learned beyond what the KL and entropy terms do.
- The clip only acts when an update uses rollouts from an *older* policy (off-policy), so the ratio can leave [0.8, 1.2].
- Shao et al.'s mechanism: low-probability tokens hit the clip bound more easily, so the update keeps pushing tokens the model already prefers. The output distribution sharpens around the model's existing habits.

**Design** (`rlvr_trl/configs/pi1_spurious_clip.yaml`): identical to E2 except
- Reward: **Bernoulli(0.5) per response**, independent of the text. Correctness and format are still *logged* (with weight 0).
- **2 optimizer steps per rollout batch:** one rollout of 512 responses feeds two updates of 256. The second update is one step off-policy, so the clip can bind.
- Same steps (500), batch per update and total samples as E2, so the two runs can be compared at matched steps.

**What we measure:** test accuracy vs. E0 and E2, the `\boxed{}` ratio (is it just format again?), entropy, and how often the clip actually binds.

- **Speaker note:** the proposal's original extension, a training-free proxy score p(1−p) for choosing the example, was dropped. It needed 2–3 more 1-shot runs on top of the selection pass. X1 costs one run.

---

## Slide 9: Extension results
**Figures (pick 2–3):**
1. `eval_curves.png`: the yellow X1 line against the others (MATH500, average and boxed ratio).
2. `training_curves.png`: crop to train accuracy and entropy. X1's entropy collapse and π1 accuracy falling to 0 are the striking panels.
3. Optional: `results_summary.png`, bottom row.

**Numbers**
| | MATH500 | 6-bench avg | MATH500 boxed % |
|---|---|---|---|
| E0 base | 35.8 | 17.5 | 60.2 |
| X1 final (step 500) | 43.0 | 20.4 | 68.4 |
| X1 best-avg (step 450) | 43.8 | 20.6 | 68.4 |
| E2 1-shot π1 (true reward) | 67.0 | 28.5 | 95.8 |

**Talking points**
- **A random reward still helps a little:** +7.2 MATH500 and +2.9 avg at step 500, about **a quarter of E2's gain** (+11.0 avg). The curve is noisy: the average swings between 16.5 and 20.6. It is only clearly above base after step 450, and the mean over steps 300–500 is +1.9 avg.
- **The gain is mostly format again:** the boxed ratio rises 60% → 68%. If accuracy-per-boxed-answer had stayed at the base model's 59.5%, the extra boxing alone would give 40.7. That is about two-thirds of the +7.2 points. The rest (≈ 2.3 points) is within noise.
- **The model forgets π1:** its train accuracy on π1 falls from about 5% to **0%** (from about step 130 on). The reward never pays for 12.8, so the 6.3% of rollouts that hit the label are not reinforced.
- **Entropy collapses:** 0.094 → **0.013**, even with the entropy bonus on. E2 stayed at about 0.07. KL to the base model ends at about 0.045, 3× E2's. The model moves *further* from the base model than with the true reward and becomes much more confident, while learning nothing about correctness. This matches Shao et al.'s "sharpening" story.
- **The clip does bind, but rarely:** it binds on **0.046% of tokens** on the off-policy steps and exactly 0 on the on-policy steps, as designed. **83% of clipped tokens hit the upper bound** (ratio > 1.2). The rate halves as entropy collapses (about 0.06% → 0.03%).
- **What we can and can't conclude:** a reward with no information about correctness gives a small, mostly format-driven gain and a strong entropy collapse in 1-shot RLVR. **We cannot show the clip caused it**, because we have no clip-off control run, and the clip touches less than 0.1% of tokens.
- **Speaker note: context from the paper's own ablation (Tab. 5).** Even weak signals move this model a lot over 2000 steps: entropy loss alone reaches 63.4 MATH500, and a wrong label ("4") reaches 57.0. Our X1 best (43.8) is far below both, at a quarter of the training.

---

## Slide 10: Main findings and limitations
**Verdict on the paper's claims (at 500 steps, 32-prompt batches)**
- ✅ **Eval pipeline and baselines reproduce:** base 17.5 vs. 17.6, format reward 28.3 vs. 28.7.
- ✅ **1-shot RLVR works:** one example gives +11.0 avg and +31.2 MATH500, at less than half the GPU time of full-set RLVR (4.3 vs. 9.5 GPU-h).
- ✅ **Post-saturation generalization reproduces:** +5.7 avg after π1 train accuracy saturates at step 45.
- ⚠️ **"1-shot ≈ full set" holds only partly:** tied through step 100 and on MATH500, but 2.7 avg behind at step 500 (80% of the full-set gain vs. the paper's 95%).
- ❌ **"1-shot beats format-only" is not reproduced in our window:** 28.5 vs. 28.3 avg. π1 is ahead on accuracy-per-boxed-answer (69.9% vs. 66.1%), so there is a hint of a non-format gain, but it is within noise.
- ❌ **More self-reflection: not observed** in 500 steps. The paper sees it after about 1250 steps.
- **Extension:** a random reward on π1 gives +2.9 avg, mostly from format, while entropy collapses and π1 accuracy goes to 0. It is consistent with the spurious-reward story, but not attributable to the clip without a control.
- **Big picture:** at this training budget, most of what RLVR gives Qwen2.5-Math-1.5B is format correction. Whatever reasoning gain is specific to the true reward needs longer training to show up.

**Limitations**
- One seed per run (as in the paper). Single-checkpoint gaps below about 2 avg points are within noise.
- Shortened schedule: about 12× fewer training samples than the paper's best π1 checkpoint. bf16 eval (about −2 avg vs. fp32).
- Only one example (π1). π13, other models and the paper's ablations are out of scope.
- Checkpoints are selected on the test set (the paper's protocol). This is harmless here because best = final for E1–E3.
- X1 has no clip-off control, and only 2 optimizer steps per rollout, so the clip rarely binds.
- The reflection-word and accuracy-per-boxed checks are crude indicators.

**Next steps:** longer π1 and format runs (1500+ steps) to test whether the format gap opens; an X1 control with the clip off; an entropy/policy-gradient ablation after saturation; the proxy-score example selection from the proposal.

---

## Backup slides (for Q&A)
- **B1: Full results table.** Use `summary.md` "Main results" (all 6 benchmarks, ours and the paper's, boxed ratios).
- **B2: Per-benchmark curves.** `eval_benchmarks.png`. AIME24 and AIME25 have 30 problems, so one question is worth 3.3 points. Peaks such as π1's 10.8 AIME24 at step 100 or DSR-sub's 15.0 at step 450 are noise.
- **B3: π1 at matched steps vs. paper Tab. 15** (`matched_step_pi1.csv`):

| Step (paper / ours) | MATH500 (paper / ours) | Boxed % (paper / ours) |
|---|---|---|
| 0 / 0 | 36.0 / 35.8 | 59.6 / 60.2 |
| 60 / 50 | 69.8 / 51.4 | 97.4 / 79.4 |
| 500 / 500 | 70.4 / 67.0 | 96.6 / 95.8 |

- **B4: E2 vs. E1 at every checkpoint** (π1 minus format, avg): +0.9, +1.3, +1.4, −0.5, +0.2, +0.6, +0.8, +0.7, +0.2, +0.2 (steps 50–500). The sign is consistent, but every gap is within noise, and the checkpoints come from the same run, so they are not independent.
- **B5: Is the paper really on-policy?** The paper's text says "8 gradient updates for each rollout step". The released script (`One-Shot-RLVR/scripts/train/training_1.5b_pi1_r128.sh`) sets `train_batch_size = ppo_mini_batch_size = 128` prompts, so there is one optimizer update per rollout (the 8 are rollouts or micro-batches). That is why the clip is inactive in E2 and why X1 needed 2 updates per rollout.
- **B6: Full deviation list.** `rlvr_trl/README.md` §3: unclamped KL, reward on the completion only, a 10 s grader timeout, eval-harness patches.

---

## Figures checklist
| Slide | File |
|---|---|
| 2 | paper Fig. 1 (screenshot from `paper.pdf`) |
| 3 | pipeline diagram (to draw) |
| 4 | π1 problem text (paper Tab. 2) |
| 5 | `reports/results_summary.png`, `reports/eval_curves.png` |
| 6 | `reports/post_saturation.png`, `reports/training_curves.png` (entropy + length panels), `reports/reflection_words.png` |
| 7 | deviation table and compute table (text) |
| 8 | small diagram: 1 rollout → 2 updates (the second one off-policy → clip can bind) |
| 9 | `reports/eval_curves.png` (X1 line), `reports/training_curves.png` (train accuracy + entropy panels) |
| B2 | `reports/eval_benchmarks.png` |
