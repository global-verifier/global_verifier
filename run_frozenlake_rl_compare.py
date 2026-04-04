#!/usr/bin/env python3
"""
Compare FrozenLake RL-only, GLOVE-only, and RL+GLOVE under the existing explicit-drift setup.

Methods:
- RL only: tabular Dyna-Q+ with an empirical transition model
- GLOVE only: reuse the checked-in FrozenLake GLOVE run from experiment_result
- RL + GLOVE: Dyna-Q+ plus post-episode local verification on mismatched (s, a) pairs
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MAPS_TO_RUN = [
    [
        "SHHHH",
        "FHHHH",
        "FHHHH",
        "FHHHH",
        "FFFFG",
    ],
    [
        "SFFFH",
        "HHHFH",
        "HHHFH",
        "HHHFF",
        "HHHHG",
    ],
    [
        "SHHHH",
        "FFFHH",
        "HHFHH",
        "HHFFH",
        "HHHFG",
    ],
]

EPISODES_PER_MAP = 20
MAX_STEPS = 20
GAMMA = 0.99


def make_frozenlake_env(desc: List[str]):
    return gym.make(
        "FrozenLake-v1",
        desc=desc,
        map_name="4x4",
        is_slippery=False,
        success_rate=1,
        reward_schedule=(1, 0, 0),
        max_episode_steps=None,
    )


def episode_to_block(episode_index: int) -> str:
    if episode_index <= EPISODES_PER_MAP:
        return "source"
    if episode_index <= 2 * EPISODES_PER_MAP:
        return "drift1"
    return "drift2"


def episode_to_phase(episode_index: int) -> str:
    if episode_index <= EPISODES_PER_MAP:
        return "env0"
    if episode_index <= 2 * EPISODES_PER_MAP:
        return "env1"
    return "env2"


@dataclass
class HyperParams:
    alpha: float
    epsilon: float
    planning_steps: int
    kappa: float
    gamma: float = GAMMA


class DynaQPlusAgent:
    def __init__(self, n_states: int, n_actions: int, hp: HyperParams, rng: np.random.Generator):
        self.n_states = n_states
        self.n_actions = n_actions
        self.hp = hp
        self.rng = rng

        self.q = np.zeros((n_states, n_actions), dtype=float)
        self.model: Dict[Tuple[int, int], Counter] = {}
        self.seen_pairs: List[Tuple[int, int]] = []
        self.seen_pair_set = set()
        self.has_real_observation: Dict[Tuple[int, int], bool] = {}
        self.visited_states = set()
        self.tau = np.zeros((n_states, n_actions), dtype=int)
        self.time = 0

    def register_state(self, state: int):
        if state in self.visited_states:
            return
        self.visited_states.add(state)
        for action in range(self.n_actions):
            self._ensure_seen(state, action)
            self.model[(state, action)] = Counter({(state, False, 0.0): 1})
            self.has_real_observation[(state, action)] = False

    def choose_action(self, state: int) -> int:
        if self.rng.random() < self.hp.epsilon:
            return int(self.rng.integers(self.n_actions))
        q_row = self.q[state]
        max_q = float(np.max(q_row))
        candidates = np.flatnonzero(np.isclose(q_row, max_q))
        return int(self.rng.choice(candidates))

    def _ensure_seen(self, s: int, a: int):
        if (s, a) not in self.seen_pair_set:
            self.seen_pair_set.add((s, a))
            self.seen_pairs.append((s, a))

    def observe_transition(self, s: int, a: int, reward: float, s_next: int, done: bool):
        self.register_state(s)
        self.register_state(s_next)
        target = reward + (0.0 if done else self.hp.gamma * float(np.max(self.q[s_next])))
        self.q[s, a] += self.hp.alpha * (target - self.q[s, a])

        self._ensure_seen(s, a)
        if not self.has_real_observation.get((s, a), False):
            self.model[(s, a)] = Counter()
            self.has_real_observation[(s, a)] = True
        counter = self.model.setdefault((s, a), Counter())
        counter[(s_next, bool(done), float(reward))] += 1
        self.time += 1
        self.tau[s, a] = self.time

    def predicted_outcome(self, s: int, a: int) -> Optional[Tuple[int, bool, float]]:
        counter = self.model.get((s, a))
        if not counter:
            return None
        return max(counter.items(), key=lambda kv: kv[1])[0]

    def replace_model_entry(self, s: int, a: int, outcome_counts: Counter):
        self._ensure_seen(s, a)
        self.has_real_observation[(s, a)] = True
        self.model[(s, a)] = Counter(outcome_counts)
        self.tau[s, a] = self.time

    def planning_update(self):
        if not self.seen_pairs:
            return
        s, a = self.seen_pairs[int(self.rng.integers(len(self.seen_pairs)))]
        counter = self.model[(s, a)]
        total = sum(counter.values())
        if total <= 0:
            return

        bonus = self.hp.kappa * math.sqrt(max(1, self.time - int(self.tau[s, a])))
        target = 0.0
        for (s_next, done, reward), count in counter.items():
            p = count / total
            next_term = 0.0 if done else self.hp.gamma * float(np.max(self.q[s_next]))
            target += p * (reward + bonus + next_term)
        self.q[s, a] += self.hp.alpha * (target - self.q[s, a])

    def plan(self, num_updates: int):
        for _ in range(num_updates):
            self.planning_update()


def run_rl_method(
    method_name: str,
    hp: HyperParams,
    seeds: Iterable[int],
    use_glove_verifier: bool,
    verify_alpha: int = 1,
) -> pd.DataFrame:
    rows = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        probe_rng = np.random.default_rng(seed + 10_000)
        base_env = make_frozenlake_env(MAPS_TO_RUN[0])
        n_states = base_env.observation_space.n
        n_actions = base_env.action_space.n
        agent = DynaQPlusAgent(n_states=n_states, n_actions=n_actions, hp=hp, rng=rng)

        episode_index = 0
        for map_idx, cur_map in enumerate(MAPS_TO_RUN):
            env = make_frozenlake_env(cur_map)

            for _ in range(EPISODES_PER_MAP):
                episode_index += 1
                state, _ = env.reset(seed=seed + episode_index)
                state = int(state)
                path_actions: List[int] = []
                mismatch_prefix: Dict[int, List[int]] = {}
                reward = 0.0
                done = False
                task_steps = 0

                for _step in range(MAX_STEPS):
                    prefix = list(path_actions)
                    action = agent.choose_action(state)
                    predicted = agent.predicted_outcome(state, action)

                    next_state, reward, terminated, truncated, _ = env.step(action)
                    next_state = int(next_state)
                    done = bool(terminated or truncated)
                    task_steps += 1
                    path_actions.append(action)

                    observed_outcome = (next_state, done, float(reward))
                    if use_glove_verifier and predicted is not None and predicted != observed_outcome:
                        key = state
                        prev_prefix = mismatch_prefix.get(key)
                        if prev_prefix is None or len(prefix) < len(prev_prefix):
                            mismatch_prefix[key] = prefix

                    agent.observe_transition(state, action, float(reward), next_state, done)
                    agent.plan(agent.hp.planning_steps)

                    state = next_state
                    if done:
                        break

                verification_interactions = 0
                active_probe_interactions = 0
                trigger_count = 0

                if use_glove_verifier and mismatch_prefix:
                    for m_state, prefix in mismatch_prefix.items():
                        trigger_count += 1
                        verified_any = False
                        for local_action in range(n_actions):
                            verified_outcomes = Counter()
                            for _ in range(verify_alpha):
                                probe_env = make_frozenlake_env(cur_map)
                                probe_state, _ = probe_env.reset(seed=int(probe_rng.integers(0, 1_000_000_000)))
                                probe_state = int(probe_state)
                                replay_ok = True

                                for replay_action in prefix:
                                    probe_state, _probe_reward, probe_term, probe_trunc, _ = probe_env.step(replay_action)
                                    probe_state = int(probe_state)
                                    verification_interactions += 1
                                    if probe_term or probe_trunc:
                                        replay_ok = False
                                        break

                                if not replay_ok or probe_state != m_state:
                                    continue

                                probe_next_state, probe_reward, probe_term, probe_trunc, _ = probe_env.step(local_action)
                                probe_next_state = int(probe_next_state)
                                verification_interactions += 1
                                active_probe_interactions += 1
                                verified_outcomes[(probe_next_state, bool(probe_term or probe_trunc), float(probe_reward))] += 1

                            if verified_outcomes:
                                agent.replace_model_entry(m_state, local_action, verified_outcomes)
                                verified_any = True

                        if verified_any:
                            agent.plan(agent.hp.planning_steps * 4)

                rows.append(
                    {
                        "method": method_name,
                        "seed": seed,
                        "episode": episode_index,
                        "block": episode_to_block(episode_index),
                        "drift_phase": episode_to_phase(episode_index),
                        "success": float(reward > 0.0),
                        "reward": float(reward),
                        "task_interactions": task_steps,
                        "env_interactions": task_steps + verification_interactions,
                        "verification_interactions": verification_interactions,
                        "active_probe_interactions": active_probe_interactions,
                        "trigger_count": trigger_count,
                    }
                )

    return pd.DataFrame(rows)


def tune_rl_hyperparams(output_dir: Path, tuning_seeds: List[int]) -> HyperParams:
    grid = []
    for alpha in [0.1, 0.25, 0.5]:
        for epsilon in [0.05, 0.1, 0.2]:
            for planning_steps in [5, 20, 50]:
                for kappa in [1e-4, 1e-3, 1e-2]:
                    grid.append(HyperParams(alpha=alpha, epsilon=epsilon, planning_steps=planning_steps, kappa=kappa))

    summary_rows = []
    best_hp = None
    best_key = None

    for hp in grid:
        df = run_rl_method(
            method_name="rl_only_tuning",
            hp=hp,
            seeds=tuning_seeds,
            use_glove_verifier=False,
        )
        source_success = float(df[df["episode"] <= EPISODES_PER_MAP]["success"].mean())
        drift_auc = float(df[df["episode"] > EPISODES_PER_MAP]["success"].mean())
        overall_success = float(df["success"].mean())
        total_interactions = float(df.groupby("seed")["env_interactions"].sum().mean())
        key = (overall_success, source_success, drift_auc, -total_interactions)
        summary_rows.append(
            {
                "alpha": hp.alpha,
                "epsilon": hp.epsilon,
                "planning_steps": hp.planning_steps,
                "kappa": hp.kappa,
                "source_success": source_success,
                "drift_auc": drift_auc,
                "overall_success": overall_success,
                "mean_total_interactions": total_interactions,
            }
        )
        if best_key is None or key > best_key:
            best_key = key
            best_hp = hp

    tuning_df = pd.DataFrame(summary_rows).sort_values(
        by=["overall_success", "source_success", "drift_auc", "mean_total_interactions"],
        ascending=[False, False, False, True],
    )
    tuning_df.to_csv(output_dir / "rl_tuning_summary.csv", index=False)
    assert best_hp is not None
    return best_hp


def parse_existing_glove_run(run_dir: Path, method_name: str = "glove_only") -> pd.DataFrame:
    summary_path = run_dir / "log" / "explorer_summary.csv"
    df_summary = pd.read_csv(summary_path)

    id2len = {}
    for name in ["exp_store.json", "depreiciate_exp_store.json"]:
        obj = json.loads((run_dir / "storage" / name).read_text())
        for exp_id, exp in obj.items():
            id2len[exp_id] = len(exp.get("action_path", []))

    import re

    start_pat = re.compile(r"^########################################################\nStart exploring at ", re.M)
    step_pat = re.compile(r"\nStep count: (\d+)\nFinal score: ([0-9.\-]+)\nAction path: (.+?)\nEnd exploring at ([0-9:_-]+)\n", re.S)
    verify_pat = re.compile(r"^-- Verifying exp: (.+?) ---$", re.M)

    rows = []
    episode_index = 0
    for log_path in sorted((run_dir / "log").glob("explorerLog_*.log")):
        text = log_path.read_text(errors="ignore")
        starts = [m.start() for m in start_pat.finditer(text)]
        for i, start in enumerate(starts):
            segment = text[start : (starts[i + 1] if i + 1 < len(starts) else len(text))]
            match = step_pat.search(segment)
            if not match:
                continue
            episode_index += 1
            step_count = int(match.group(1))
            reward = float(match.group(2))
            verify_ids = verify_pat.findall(segment)
            verification_interactions = sum(id2len[exp_id] for exp_id in verify_ids)
            active_probe_interactions = len(verify_ids)
            rows.append(
                {
                    "method": method_name,
                    "seed": "existing_gpt4o_run",
                    "episode": episode_index,
                    "block": episode_to_block(episode_index),
                    "drift_phase": episode_to_phase(episode_index),
                    "success": float(reward > 0.0),
                    "reward": reward,
                    "task_interactions": step_count,
                    "env_interactions": step_count + verification_interactions,
                    "verification_interactions": verification_interactions,
                    "active_probe_interactions": active_probe_interactions,
                    "trigger_count": active_probe_interactions,
                }
            )

    parsed_df = pd.DataFrame(rows)
    if len(parsed_df) != len(df_summary):
        raise ValueError(f"Parsed {len(parsed_df)} episodes from logs but summary has {len(df_summary)} rows")
    return parsed_df


def first_recovery(episode_df: pd.DataFrame, block: str) -> float:
    sub = episode_df[episode_df["block"] == block]
    hits = sub.index[sub["success"] > 0].tolist()
    if not hits:
        return float(EPISODES_PER_MAP + 1)
    first_idx = hits[0]
    return float(sub.loc[first_idx, "episode"] - sub["episode"].min() + 1)


def summarize_method(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, method_df in df.groupby("method"):
        per_seed = []
        for seed, seed_df in method_df.groupby("seed"):
            seed_df = seed_df.sort_values("episode")
            per_seed.append(
                {
                    "seed": seed,
                    "source_success": float(seed_df[seed_df["block"] == "source"]["success"].mean()),
                    "drift1_success": float(seed_df[seed_df["block"] == "drift1"]["success"].mean()),
                    "drift2_success": float(seed_df[seed_df["block"] == "drift2"]["success"].mean()),
                    "post_drift_auc": float(seed_df[seed_df["block"].isin(["drift1", "drift2"])]["success"].mean()),
                    "first_recovery_drift1": first_recovery(seed_df, "drift1"),
                    "first_recovery_drift2": first_recovery(seed_df, "drift2"),
                    "total_env_interactions": float(seed_df["env_interactions"].sum()),
                    "verification_interactions": float(seed_df["verification_interactions"].sum()),
                    "active_probe_interactions": float(seed_df["active_probe_interactions"].sum()),
                    "trigger_count": float(seed_df["trigger_count"].sum()),
                }
            )
        per_seed_df = pd.DataFrame(per_seed)
        numeric_cols = [c for c in per_seed_df.columns if c != "seed"]
        mean_row = {f"{col}_mean": float(per_seed_df[col].mean()) for col in numeric_cols}
        std_row = {f"{col}_std": float(per_seed_df[col].std(ddof=0)) for col in numeric_cols}
        rows.append({"method": method, "num_runs": len(per_seed_df), **mean_row, **std_row})
    return pd.DataFrame(rows)


def create_plot(df: pd.DataFrame, output_path: Path):
    plt.figure(figsize=(11, 5.5))
    method_order = ["rl_only", "glove_only", "rl_plus_glove"]
    colors = {
        "rl_only": "#1f77b4",
        "glove_only": "#ff7f0e",
        "rl_plus_glove": "#2ca02c",
    }
    labels = {
        "rl_only": "RL only (Dyna-Q+)",
        "glove_only": "GLOVE only",
        "rl_plus_glove": "RL + GLOVE",
    }

    for method in method_order:
        method_df = df[df["method"] == method].copy()
        if method_df.empty:
            continue
        per_episode = method_df.groupby("episode")["success"].agg(["mean", "std"]).reset_index()
        per_episode["smooth_mean"] = per_episode["mean"].rolling(window=4, min_periods=1).mean()
        per_episode["smooth_std"] = per_episode["std"].fillna(0.0).rolling(window=4, min_periods=1).mean()
        x = per_episode["episode"].to_numpy()
        y = per_episode["smooth_mean"].to_numpy()
        s = per_episode["smooth_std"].to_numpy()
        plt.plot(x, y, label=labels[method], color=colors[method], linewidth=2.3)
        if method != "glove_only":
            plt.fill_between(x, np.clip(y - s, 0, 1), np.clip(y + s, 0, 1), color=colors[method], alpha=0.18)

    for x in [20, 40]:
        plt.axvline(x=x, color="black", linestyle="--", linewidth=1.2, alpha=0.6)
    plt.text(10, 1.02, "Source", ha="center")
    plt.text(30, 1.02, "Drift 1", ha="center")
    plt.text(50, 1.02, "Drift 2", ha="center")
    plt.ylim(-0.02, 1.08)
    plt.xlim(1, 60)
    plt.xlabel("Episode")
    plt.ylabel("Success Rate")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def write_summary_markdown(
    output_path: Path,
    best_hp: HyperParams,
    summary_df: pd.DataFrame,
    glove_run_dir: Path,
):
    summary = summary_df.set_index("method")

    def fmt(mean_key: str, std_key: str, method: str) -> str:
        mean = summary.loc[method, mean_key]
        std = summary.loc[method, std_key]
        return f"{mean:.3f} ± {std:.3f}"

    lines = []
    lines.append("# FrozenLake RL vs GLOVE Comparison")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append("- Environment: existing FrozenLake explicit-drift setting from `run_frozenlake_cli.py`")
    lines.append("- Blocks: 3 maps x 20 episodes = 60 episodes total")
    lines.append("- RL baseline: tabular Dyna-Q+ with empirical transition model")
    lines.append("- RL + GLOVE: Dyna-Q+ plus post-episode local verification on mismatched `(s, a)`")
    lines.append(f"- GLOVE only: reused existing checked-in run `{glove_run_dir}`")
    lines.append("")
    lines.append("## Selected RL Hyperparameters")
    lines.append("")
    lines.append(f"- alpha: `{best_hp.alpha}`")
    lines.append(f"- epsilon: `{best_hp.epsilon}`")
    lines.append(f"- planning_steps: `{best_hp.planning_steps}`")
    lines.append(f"- kappa: `{best_hp.kappa}`")
    lines.append(f"- gamma: `{best_hp.gamma}`")
    lines.append("")
    lines.append("## Summary Table")
    lines.append("")
    lines.append("| Method | Source Success | Drift1 Success | Drift2 Success | Post-drift AUC | First Recovery D1 | First Recovery D2 | Total Interactions | Verification Interactions | Triggers |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for method in ["rl_only", "glove_only", "rl_plus_glove"]:
        row = summary.loc[method]
        if int(row["num_runs"]) == 1:
            source = f"{row['source_success_mean']:.3f}"
            d1 = f"{row['drift1_success_mean']:.3f}"
            d2 = f"{row['drift2_success_mean']:.3f}"
            auc = f"{row['post_drift_auc_mean']:.3f}"
            fr1 = f"{row['first_recovery_drift1_mean']:.1f}"
            fr2 = f"{row['first_recovery_drift2_mean']:.1f}"
            total_i = f"{row['total_env_interactions_mean']:.1f}"
            verify_i = f"{row['verification_interactions_mean']:.1f}"
            triggers = f"{row['trigger_count_mean']:.1f}"
        else:
            source = fmt("source_success_mean", "source_success_std", method)
            d1 = fmt("drift1_success_mean", "drift1_success_std", method)
            d2 = fmt("drift2_success_mean", "drift2_success_std", method)
            auc = fmt("post_drift_auc_mean", "post_drift_auc_std", method)
            fr1 = fmt("first_recovery_drift1_mean", "first_recovery_drift1_std", method)
            fr2 = fmt("first_recovery_drift2_mean", "first_recovery_drift2_std", method)
            total_i = fmt("total_env_interactions_mean", "total_env_interactions_std", method)
            verify_i = fmt("verification_interactions_mean", "verification_interactions_std", method)
            triggers = fmt("trigger_count_mean", "trigger_count_std", method)
        lines.append(
            f"| `{method}` | {source} | {d1} | {d2} | {auc} | {fr1} | {fr2} | {total_i} | {verify_i} | {triggers} |"
        )

    lines.append("")
    lines.append("## Takeaways")
    lines.append("")
    rl = summary.loc["rl_only"]
    glove = summary.loc["glove_only"]
    hybrid = summary.loc["rl_plus_glove"]

    lines.append(
        f"- RL only reaches post-drift AUC `{rl['post_drift_auc_mean']:.3f}` with total interactions `{rl['total_env_interactions_mean']:.1f}`."
    )
    lines.append(
        f"- GLOVE only reaches post-drift AUC `{glove['post_drift_auc_mean']:.3f}` with total interactions `{glove['total_env_interactions_mean']:.1f}`."
    )
    lines.append(
        f"- RL + GLOVE reaches post-drift AUC `{hybrid['post_drift_auc_mean']:.3f}` with total interactions `{hybrid['total_env_interactions_mean']:.1f}`, including `{hybrid['verification_interactions_mean']:.1f}` verification interactions."
    )
    lines.append("")
    lines.append("Interpretation:")
    if hybrid["post_drift_auc_mean"] > max(rl["post_drift_auc_mean"], glove["post_drift_auc_mean"]):
        lines.append("- RL + GLOVE is best in this FrozenLake setting, suggesting that GLOVE is complementary to model-based RL rather than redundant.")
    elif rl["post_drift_auc_mean"] >= max(glove["post_drift_auc_mean"], hybrid["post_drift_auc_mean"]):
        lines.append("- RL only is strongest here, which suggests that classical model-based RL can adapt well in this small structured MDP.")
    else:
        lines.append("- GLOVE only remains strongest here, which suggests that active verification is still highly effective even in an RL-friendly setting.")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run FrozenLake RL vs GLOVE comparison.")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data/xingkun/experiment_result/frozenlake_rl_glove_compare"),
    )
    p.add_argument(
        "--glove-run-dir",
        type=Path,
        default=Path("/data/xingkun/experiment_result/gpt4o/gpt4o-frozenlake-explicit/log_frozenlake_gpt-4o_memorybank_True_True"),
    )
    p.add_argument("--tuning-seeds", type=int, default=10)
    p.add_argument("--eval-seeds", type=int, default=20)
    p.add_argument("--verify-alpha", type=int, default=1)
    return p


def main() -> int:
    args = build_argparser().parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    tuning_seeds = list(range(args.tuning_seeds))
    eval_seeds = list(range(args.eval_seeds))

    best_hp = tune_rl_hyperparams(output_dir=output_dir, tuning_seeds=tuning_seeds)

    rl_only_df = run_rl_method(
        method_name="rl_only",
        hp=best_hp,
        seeds=eval_seeds,
        use_glove_verifier=False,
        verify_alpha=args.verify_alpha,
    )
    rl_plus_glove_df = run_rl_method(
        method_name="rl_plus_glove",
        hp=best_hp,
        seeds=eval_seeds,
        use_glove_verifier=True,
        verify_alpha=args.verify_alpha,
    )
    glove_only_df = parse_existing_glove_run(args.glove_run_dir, method_name="glove_only")

    all_df = pd.concat([rl_only_df, glove_only_df, rl_plus_glove_df], ignore_index=True)
    all_df.to_csv(output_dir / "per_episode_results.csv", index=False)

    summary_df = summarize_method(all_df)
    summary_df.to_csv(output_dir / "summary_table.csv", index=False)

    create_plot(all_df, output_dir / "frozenlake_rl_glove_compare.png")
    write_summary_markdown(output_dir / "summary.md", best_hp, summary_df, args.glove_run_dir)

    print(f"Saved outputs to {output_dir}")
    print(f"Best hyperparameters: {best_hp}")
    print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
