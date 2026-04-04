# Task: Run a FrozenLake comparison between RL-only, GLOVE-only, and RL+GLOVE

## Goal

Run a focused comparison **only in FrozenLake** using the code in this repository branch:

- Repo: `https://github.com/global-verifier/global_verifier/tree/main_20260122`

Do **not** spend time locating FrozenLake files or entrypoints — assume you already know the relevant code paths and scripts in this repo.

The comparison should include exactly these three methods:

1. **RL only**  
   Use a strong classical **model-based RL** baseline:
   > **Tabular Dyna-Q+ with an empirical transition model**

2. **GLOVE only**  
   Use the existing FrozenLake GLOVE setup already implemented in this repo.

3. **RL + GLOVE**  
   Combine the RL baseline with GLOVE’s verification mechanism.

The purpose is to test, in the most RL-friendly setting we have, whether:
- RL alone can adapt to environment drift,
- GLOVE alone can adapt to environment drift,
- and whether **RL + GLOVE** provides additional benefit.

---

## Why this RL baseline

Use **Dyna-Q+**, not DQN/PPO/A2C/plain Q-learning.

Reasons:
- It is a genuine **model-based RL** baseline.
- It is classically designed for **changing / non-stationary environments**.
- FrozenLake is a small discrete MDP, so a **tabular** model-based RL method is the right comparison.
- It directly addresses the reviewer’s framing without introducing unnecessary instability from deep RL.

---

## Experimental scope

Use **only FrozenLake**.

Reuse the existing FrozenLake setup from this repo as-is:
- same drift schedule,
- same reward definition,
- same map generation or map files,
- same episode schedule,
- same evaluation protocol,
- same success criterion.

Do **not** invent a new FrozenLake setting unless absolutely necessary.

---

## Methods to run

## 1) RL only = Dyna-Q+

Implement **tabular Dyna-Q+** with:
- Q-table `Q[s,a]`
- empirical transition model from observed transitions
- empirical reward estimate per `(s,a)`
- planning updates after each real interaction
- Dyna-Q+ exploration bonus

### Real interaction step
At each real step:
1. choose action via epsilon-greedy on `Q`
2. observe `(s, a, r, s_next, done)`
3. do a standard Q-learning update
4. update the empirical model:
   - transition counts for `(s,a,s_next)`
   - average reward for `(s,a)`
5. update recency / tau for Dyna-Q+

### Planning step
After each real step, run `n_planning` planning updates.
For each update:
1. sample a previously seen `(s,a)`
2. build empirical `P_hat(s'|s,a)`
3. build `r_hat(s,a)`
4. add Dyna-Q+ bonus:
   - `bonus = kappa * sqrt(t - tau[s][a])`
5. update Q using either:
   - the expected backup over `P_hat`, or
   - a sampled `s'` from `P_hat`

For slippery FrozenLake, prefer the **empirical transition distribution**, not a deterministic last-transition model.

---

## 2) GLOVE only

Use the repo’s existing FrozenLake GLOVE implementation directly.

If rerunning GLOVE is easy in this environment, rerun it.  
If not, reuse checked-in FrozenLake GLOVE logs/results from the repo, as long as they match the same drift schedule and evaluation setting.

Do not change the method.

---

## 3) RL + GLOVE

Build a hybrid where:
- **Dyna-Q+** remains the action-selection and planning backbone
- **GLOVE** acts as a local verification / realignment layer over the remembered transition behavior of a given `(s,a)`

### Minimal hybrid definition
When the RL agent revisits a state-action pair `(s,a)` and observes an outcome that conflicts with its remembered local transition/reward expectation:
1. treat this as a GLOVE-style conflict signal
2. trigger GLOVE-style verification on that `(s,a)` with probing budget `alpha`
3. reconstruct the local empirical transition / reward estimate for that `(s,a)`
4. replace the stale local model entry with the verified one
5. continue Dyna-Q+ planning using the updated local model

This is the cleanest way to test whether GLOVE provides additional value **on top of** a model-based RL learner.

### Important
Do not give RL+GLOVE any oracle information about drift time.  
The hybrid should detect and verify based only on online interaction.

---

## Fairness constraints

All three methods must use:
- the same FrozenLake environment
- the same drift points
- the same episode count
- the same reset protocol
- the same evaluation seeds where possible

Do not give any method privileged access to:
- true drift time
- future maps
- hidden environment internals beyond what the repo already exposes

---

## Hyperparameters

Use a **small grid search** for the RL baseline.

Tune:
- `alpha` in `{0.1, 0.25, 0.5}`
- `epsilon` in `{0.05, 0.1, 0.2}`
- `planning_steps` in `{5, 20, 50}`
- `kappa` in `{1e-4, 1e-3, 1e-2}`
- `gamma = 0.99`

If this is too expensive, reduce the grid slightly, but keep at least:
- multiple `planning_steps`
- multiple `kappa`

For **RL + GLOVE**:
- use the best RL hyperparameters found above
- use the repo’s default / paper-consistent GLOVE hyperparameters if available
- only tune GLOVE hyperparameters if they are clearly exposed and cheap to sweep

---

## Metrics

Please report the following for all three methods:

1. **Per-episode success** (0/1)
2. **Per-episode reward**
3. **Per-episode environment interactions**
4. **First recovered success after each drift**
5. **Block average success**
   - source block
   - post-drift block 1
   - post-drift block 2
6. **Post-drift recovery AUC**
7. **Total environment interactions**
8. For methods using GLOVE:
   - verification / probing interactions
   - number of verification triggers

If the existing FrozenLake experiment already uses a 60-episode protocol or block structure, preserve it.

---

## Outputs to generate

### 1) Per-episode CSV
Create a tidy CSV with columns like:
- `method`
- `seed`
- `episode`
- `block`
- `success`
- `reward`
- `env_interactions`
- `verification_interactions`
- `trigger_count`
- `drift_phase`

### 2) Summary table
Create a compact summary table with:
- source-block avg success
- drift1-block avg success
- drift2-block avg success
- first recovered success after drift1
- first recovered success after drift2
- total environment interactions
- verification interactions (for GLOVE / RL+GLOVE)

### 3) Plot
Create one plot overlaying:
- RL only
- GLOVE only
- RL + GLOVE

Plot:
- episode on x-axis
- success rate on y-axis
- mark drift points clearly

If possible, show mean ± std across seeds.

### 4) Short written summary
Write a short markdown summary that states:
- what was implemented
- what hyperparameters were selected
- whether RL alone adapts
- whether GLOVE alone adapts
- whether RL + GLOVE improves over RL alone or GLOVE alone
- what this implies for rebuttal

---

## Interpretation rule

Be honest.

### If RL only is worse than GLOVE
Say that even in a reviewer-favorable small discrete setting, GLOVE still adapts faster under drift.

### If RL only is competitive
Say that model-based RL can adapt in this structured setting, but that does not remove the relevance of GLOVE for memory-augmented agents.

### If RL + GLOVE is best
Highlight that GLOVE is complementary to model-based RL rather than redundant.

### If RL only is best
Report it clearly and summarize what that means.

---

## What not to do

- Do not use deep RL as the main baseline.
- Do not change the FrozenLake setting unless required.
- Do not introduce oracle drift labels.
- Do not compare on different drift schedules.
- Do not hide negative results.
- Do not spend time rediscovering the FrozenLake code path.

---

## Suggested file outputs

Use repo-consistent naming, but a structure like this is fine:

- `results/frozenlake_rl_only/per_episode.csv`
- `results/frozenlake_glove_only/per_episode.csv`
- `results/frozenlake_rl_glove/per_episode.csv`
- `results/frozenlake_compare/summary_table.csv`
- `results/frozenlake_compare/compare_plot.png`
- `results/frozenlake_compare/summary.md`

---

## Final deliverable

Please return:

1. Code changes
2. Exact run commands
3. Selected hyperparameters
4. All result tables/plots
5. A short rebuttal-ready summary in academic tone