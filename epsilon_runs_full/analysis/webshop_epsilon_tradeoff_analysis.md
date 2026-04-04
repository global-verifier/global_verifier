# WebShop Epsilon-Cost Tradeoff Results

## Main Summary

| epsilon | episodes | strict_success | positive_reward_rate | avg_reward | avg_step_count | avg_verify_env_steps | avg_verify_replay_steps | avg_verify_probe_steps | avg_verified_trigger_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 60 | 0.033333 | 0.533333 | 0.408333 | 10.933333 | 38.833333 | 34.033333 | 4.8 | 4.8 |
| 0.5 | 60 | 0.683333 | 0.683333 | 0.683333 | 8.85 | 1.483333 | 1.283333 | 0.2 | 0.2 |
| 1 | 60 | 0.683333 | 0.683333 | 0.683333 | 8.666667 | 1.4 | 1.2 | 0.2 | 0.2 |

## Triggered-Episode View

| epsilon | episodes | triggered_episode_rate | avg_verify_env_steps | avg_verify_env_steps_if_triggered | avg_verified_trigger_count_if_triggered | avg_verify_replay_if_triggered | avg_verify_probe_if_triggered | final_score_counts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 60 | 0.616667 | 38.833333 | 62.972973 | 7.783784 | 55.189189 | 7.783784 | {0.0: 28, 0.75: 30, 1.0: 2} |
| 0.5 | 60 | 0.033333 | 1.483333 | 44.5 | 6 | 38.5 | 6 | {0.0: 19, 1.0: 41} |
| 1 | 60 | 0.033333 | 1.4 | 42 | 6 | 36 | 6 | {0.0: 19, 1.0: 41} |

## Key Findings

- Compared with epsilon=0.0, epsilon=0.5 changes strict success by +0.650, avg reward by +0.275, and avg verification env steps by -37.350.
- Compared with epsilon=0.0, epsilon=1.0 changes strict success by +0.650, avg reward by +0.275, and avg verification env steps by -37.433.
- The main cost reduction comes from much lower trigger frequency rather than cheaper triggered verifications.
- epsilon=0.5 and epsilon=1.0 have identical reward/success in this run, suggesting saturation by epsilon=0.5.
- epsilon=0.0 still produces many 0.75 reward episodes, consistent with confirm_purchase state aliasing.