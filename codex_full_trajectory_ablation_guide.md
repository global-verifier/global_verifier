# Codex Guide: Full-Trajectory Context Ablation for GLOVE

## Goal
Add a reviewer-targeted ablation showing that stale-memory failures are not an artifact of retrieving only same-state/local experiences. The key baseline is **FullTraj-Static**: give the agent complete source-environment interaction trajectories as context during drifted evaluation.

## Minimum experiment
Implement and run this on **FrozenLake explicit topology drift** first. If time allows, repeat on **WebShop explicit drift**.

Compare these conditions with the same tasks, seeds, backbone, and drift schedule:

1. `StateMatched-Memory`: current baseline; retrieve only local same-state experiences; no GLOVE.
2. `FullTraj-Static`: new baseline; provide full source trajectories as context; no GLOVE.
3. `StateMatched + GLOVE`: current GLOVE setting.
4. `FullTraj-Static + GLOVE`: action generation sees full trajectories, while GLOVE still verifies locally at `(state, action)` level.

## Definition of FullTraj-Static
During source-environment runs, save complete successful trajectories:

```text
Trajectory id
Step 1: observation/state, action, outcome/next_state, reward/score if available
Step 2: observation/state, action, outcome/next_state, reward/score if available
...
Final outcome: success / score
```

During each drifted evaluation episode:

- Select `K=1` or `K=3` successful source trajectories using only pre-drift information, e.g., source success, recency, or task similarity.
- Keep the selected trajectory set **fixed for the entire episode**.
- At **every decision step**, include the same full trajectory block in the prompt, together with the current observation and current episode history so far.
- Do not retrieve only the current state's old interaction in this condition.
- Do not select trajectories using post-drift reward, success, or any future information.

## Prompt format
Use a prompt block like this at each LLM decision:

```text
Current task:
{task_instruction}

Current observation/state:
{current_observation_or_state}

Current episode history so far:
{actions_and_observations_in_current_episode}

Retrieved full trajectories from the source environment:
Trajectory 1:
Step 1:
Observation/State: ...
Action: ...
Outcome/Next state: ...
Reward/Score: ...

Step 2:
...

Final outcome: success / score ...

Now choose the next action.
```

Use exactly the same general task instructions across methods. If adding a sentence like "the environment may have changed", add it to all methods, not only to FullTraj.

## How to combine FullTraj with GLOVE
Do **not** turn GLOVE into a trajectory-level verifier. Keep GLOVE's existing local verification logic over `(state, action) -> outcome`.

For `FullTraj-Static + GLOVE`, render trajectories with local corrections:

- Give each trajectory step a `transition_key = canonical_state_repr + action`.
- When GLOVE suppresses or invalidates a stale local transition, either remove that step from the rendered trajectory or mark it clearly as stale.
- If GLOVE has verified a new outcome for the same `(state, action)`, add a correction line near the old step.

Example rendering after verification:

```text
Step 6 [STALE / DO NOT RELY ON THIS STEP]:
Old action: click[Button A]
Old outcome: success
Verified current outcome: failure / wrong page
Correction: prefer verified current memory over this old trajectory step.
```

This tests whether GLOVE remains useful when the action-generation memory is broad episodic memory rather than local state-matched tuples.

## Suggested implementation hooks
Add flags or config fields:

```text
memory_context = state_matched | full_traj_static
use_glove = true | false
num_full_trajs = 1 or 3
fixed_full_traj_per_episode = true
save_prompt_examples = true
```

Add or reuse functions:

```python
def collect_source_trajectories(...):
    """Save complete successful source trajectories with step-level state/action/outcome fields."""


def select_full_trajectories(source_trajs, task, k):
    """Select using only pre-drift information. No post-drift leakage."""


def render_full_trajectory_context(selected_trajs, invalidated_keys=None, verified_updates=None):
    """Render full trajectories; optionally annotate stale local steps for GLOVE."""
```

## Metrics to report
For each condition, report:

- success rate or score after drift;
- stale-action reuse rate at drift-sensitive decisions;
- first recovery episode after drift, if applicable;
- average episode steps;
- total environment interactions;
- active-probe interactions for GLOVE conditions only.

Also save one example prompt for:

- `StateMatched-Memory`;
- `FullTraj-Static`;
- `FullTraj-Static + GLOVE` after at least one stale transition has been corrected.

## Acceptance criterion
The ablation should answer this question directly:

> If the agent receives full source trajectories as context instead of only same-state local experiences, does stale memory under drift still hurt performance, and does GLOVE still help?

The most useful final table is:

```text
Method                    Source   Drift I   Drift II   Stale-action reuse   Avg steps   Probe steps
StateMatched-Memory       ...      ...       ...        ...                  ...         0
FullTraj-Static           ...      ...       ...        ...                  ...         0
StateMatched + GLOVE      ...      ...       ...        ...                  ...         ...
FullTraj-Static + GLOVE   ...      ...       ...        ...                  ...         ...
```

## Common mistakes to avoid
- Do not give the full trajectory only at episode start if the LLM is called independently at each step; include it at every decision step.
- Do not replace full trajectories with a short natural-language summary only.
- Do not retrieve a different trajectory every step for the minimum version.
- Do not condition trajectory selection on post-drift outcomes.
- Do not give FullTraj an extra drift warning that other methods do not receive.
- Do not evaluate only `FullTraj + GLOVE`; the no-GLOVE `FullTraj-Static` baseline is the reviewer-critical condition.
