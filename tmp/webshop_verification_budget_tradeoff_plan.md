# WebShop Epsilon-Cost Tradeoff Plan

## Purpose

This document records the concrete plan for the WebShop experiment that will be used to answer the reviewer request about the tradeoff between:

- sensitivity
- verification cost

In this paper there is only **one sensitivity variable**, namely:

- `epsilon`

This document therefore uses **only `epsilon`** and does **not** introduce any extra trigger-threshold variable such as `tau`.


## Main Experimental Principle

For this round, we will:

- sweep `epsilon`
- measure the actual verification cost that emerges under each `epsilon`
- compare performance and cost directly

So the tradeoff is:

- **x-axis / cost side**: actual verification budget consumed
- **control variable**: `epsilon`

We do **not** need a second sensitivity variable.


## Main Conclusion From Discussion

For WebShop, the most appropriate definition of **verification budget** is:

**verification-only extra environment steps**

That is, we count the extra environment interactions that are spent only for verification / realignment, instead of counting:

- number of verification calls
- wall-clock time
- token usage

The reason is that in WebShop one verification event does **not** have constant cost:

- sometimes we only need to probe one action at the target state
- sometimes we must replay a long prefix to return to the target context first

So the fairest notion of budget is the actual number of extra environment steps consumed by verification.


## Core Budget Definitions

### 1. Primary Budget Metric

`B_env`

Definition:

- total extra environment steps used only for verification / realignment

This should include:

- replay steps used to return to a target state for verification
- probe steps used to test a candidate action or outcome
- repeated probes when multiple checks are performed

This should **not** include:

- normal exploration steps that would have happened anyway
- pure in-memory conflict scanning
- store cleanup or bookkeeping without environment interaction


### 2. Secondary Cost Metrics

For analysis and tables, also log:

- `B_replay`: replay steps per episode used only to return to verification states
- `B_probe`: probe steps per episode used only to test candidate transitions
- `N_verify`: number of verified triggers per episode

These are not the main budget axis, but they help explain where the cost comes from.


## Epsilon

`epsilon` is the only sensitivity variable in this plan.

Operationally, `epsilon` controls how coarse or strict the relevant state matching is in the WebShop verification logic.

Recommended initial sweep:

- `epsilon in {0.0, 0.5, 1.0}`

If needed later, we can make it denser:

- `epsilon in {0.0, 0.25, 0.5, 0.75, 1.0}`


## Important WebShop Issue To Keep In Mind

In the current WebShop setup, `confirm_purchase` is a very coarse state.

This means:

- different hidden contexts can map to the same visible `confirm_purchase/<session_id>` state
- the same visible state-action pair can lead to different done pages and different rewards

This matters because changing `epsilon` will change:

- how many conflicts are detected
- how often verification is triggered
- how much extra verification cost is actually incurred

So for this experiment:

- `epsilon` is the only sensitivity variable
- verification budget is measured as the actual extra cost induced by that `epsilon`


## Required Code Changes

The code changes should be guided by the following requirements.

### A. Add Verification Budget Instrumentation

Add counters for verification-only extra steps:

- `verify_env_steps`
- `verify_replay_steps`
- `verify_probe_steps`
- `verified_trigger_count`

These should be reset at the start of each episode and recorded at the end of each episode.


### B. Distinguish Normal Exploration From Verification

Whenever the agent enters the verification / realignment routine:

- replay steps should increment `verify_env_steps` and `verify_replay_steps`
- probe steps should increment `verify_env_steps` and `verify_probe_steps`
- normal exploration steps should not affect these counters


### C. Add Epsilon As The Only Sensitivity Knob

Introduce `epsilon` as a configurable argument.

Expected behavior:

- changing `epsilon` changes how sensitive the system is to the ambiguous WebShop state matching problem
- no additional trigger-threshold variable should be introduced in this round


### D. Export The New Metrics

For each episode, export at least:

- `epsilon`
- `verify_env_steps`
- `verify_replay_steps`
- `verify_probe_steps`
- `verified_trigger_count`
- final reward / success
- episode step count

Preferably write these to a CSV so plotting is easy.


### E. CLI Support

Expose the following knob through the WebShop runner:

- `--epsilon`

This round does **not** need a separate `tau` or trigger-threshold argument.


## Recommended Experiment Order

### Phase 1: Instrumentation

First make sure we can correctly log:

- per-episode verification-only extra env steps
- replay/probe breakdown
- verified trigger count
- final reward / success


### Phase 2: Epsilon Sweep

Run the WebShop experiment with:

- fixed environment and model setting
- `epsilon in {0.0, 0.5, 1.0}`

Goal:

- measure how the actual verification cost changes with `epsilon`
- measure how performance changes with `epsilon`
- identify whether gains saturate as verification cost increases


### Phase 3: Optional Denser Sweep

If the three-point sweep is too coarse, expand to:

- `epsilon in {0.0, 0.25, 0.5, 0.75, 1.0}`


## Recommended Table Template

### Main Table

| Env | `epsilon` | Avg extra verify steps / ep | Replay steps / ep | Probe steps / ep | Verified triggers / ep | Success rate | Avg reward | Avg steps / ep | Improvement vs baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WebShop | 0.0 |  |  |  |  |  |  |  |  |
| WebShop | 0.5 |  |  |  |  |  |  |  |  |
| WebShop | 1.0 |  |  |  |  |  |  |  |  |


### Optional Denser Table

| Env | `epsilon` | Avg extra verify steps / ep | Replay steps / ep | Probe steps / ep | Verified triggers / ep | Success rate | Avg reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| WebShop | 0.00 |  |  |  |  |  |  |
| WebShop | 0.25 |  |  |  |  |  |  |
| WebShop | 0.50 |  |  |  |  |  |  |
| WebShop | 0.75 |  |  |  |  |  |  |
| WebShop | 1.00 |  |  |  |  |  |  |


## Recommended Figures

### Figure 1

x-axis:

- average extra verification env steps per episode

y-axis:

- success rate

Point label / legend:

- `epsilon`

Purpose:

- directly show where the gains saturate as verification cost increases


### Figure 2

x-axis:

- `epsilon`

y-axis:

- average extra verification env steps per episode

Purpose:

- show how more sensitive settings change the actual verification cost


### Figure 3

x-axis:

- `epsilon`

y-axis:

- average reward

Purpose:

- show the final performance-cost tradeoff using only the paper's sensitivity variable


## Recommended Reporting Language

When writing the paper / rebuttal, describe the setup as:

> We use the paper's sensitivity variable `epsilon` as the only sensitivity control, and quantify verification budget in WebShop by the number of extra environment interaction steps spent exclusively on verification and realignment, including replay steps required to return to a target state and probe steps used to test candidate transitions.

This wording is preferred over:

- number of verification calls
- wall-clock time
- token count

because those are less comparable across verification events in WebShop.


## Immediate Next Action

The next coding step should implement:

1. verification-only step counters
2. `epsilon` as the only exposed sensitivity knob
3. CSV logging for the new metrics
4. WebShop CLI support for sweeping `epsilon`

After that, run the three-point epsilon sweep first, confirm logging is correct, and then expand to the denser epsilon grid if needed.
