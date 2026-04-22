import os
import copy

from analyzer.explorer_run_analyzer import ExplorerRunAnalyzer
from plugin_loader import load_explorer_model, load_adaptor, load_exp_backend
from utils import log_flush, get_timestamp, get_timestamp_ms, is_success_trail, extract_exp_ids
from config import explorer_settings
import time

class Explorer:
    def __init__(
        self,
        start_timestep: int = 0,
        model_name: str = None,
        env_name: str = None,
        memory_env: str = None,
        max_steps: int = None,
        use_memory: bool = True,
        # use_experience: bool = None,
        # save_experience: bool = None,
        threshold: float = None,
        decay_rate: float = None,
        log_dir: str = None,
        backend_log_dir: str = None,
        storage_path: str = None,
        depreiciate_exp_store_path: str = None,
        desc=None,
        force=None,
        goal_rewards=None,
        enable_confirm_purchase=None,
        correct_index=None,
        session=None,
        use_api=False,
        use_global_verifier=False,
        memory_context: str = None,
        num_full_trajs: int = None,
        fixed_full_traj_per_episode: bool = None,
        save_prompt_examples: bool = None,
        experiment_phase: str = None,
        enable_path_conflict_probe: bool = None,
        ):
        self.source_success_trajectories = []
        self.current_episode_full_trajs = []
        self.stale_transition_keys = set()
        self.verified_transition_updates = {}
        self.stale_transition_details = {}
        self.saved_prompt_tags = set()

        # Add plug in
        self.explorer_model = load_explorer_model(model_name or explorer_settings["model_name"], use_api=use_api)
        self.init_after_model(
            model_name=model_name,
            env_name=env_name,
            memory_env=memory_env,
            max_steps=max_steps,
            use_memory=use_memory,
            # use_experience=use_experience,
            # save_experience=save_experience,
            start_timestep=start_timestep,
            threshold=threshold,
            decay_rate=decay_rate,
            log_dir=log_dir,
            backend_log_dir=backend_log_dir,
            storage_path=storage_path,
            depreiciate_exp_store_path=depreiciate_exp_store_path,
            desc=desc,
            force=force,
            goal_rewards=goal_rewards,
            enable_confirm_purchase=enable_confirm_purchase,
            correct_index=correct_index,
            session=session,
            use_global_verifier=use_global_verifier,
            memory_context=memory_context,
            num_full_trajs=num_full_trajs,
            fixed_full_traj_per_episode=fixed_full_traj_per_episode,
            save_prompt_examples=save_prompt_examples,
            experiment_phase=experiment_phase,
            enable_path_conflict_probe=enable_path_conflict_probe,
        )

    def init_after_model(
        self,
        start_timestep=None,
        model_name=None,
        env_name=None,
        memory_env=None,
        max_steps=None,
        use_memory=None,
        threshold=None,
        decay_rate=None,
        log_dir=None,
        backend_log_dir=None,
        storage_path=None,
        depreiciate_exp_store_path=None,
        desc=None,
        force=None,
        goal_rewards=None,
        enable_confirm_purchase=None,
        correct_index=None,
        session=None,
        use_global_verifier=False,
        memory_context=None,
        num_full_trajs=None,
        fixed_full_traj_per_episode=None,
        save_prompt_examples=None,
        experiment_phase=None,
        enable_path_conflict_probe=None,
    ):
        """
        Finish initialization steps that do not require reloading the explorer_model.
        Separated for reuse when re-running init logic while keeping the same model.
        """
        # Update hyperparameters (prefer provided args, else config defaults or existing values)
        self.model_name = model_name or getattr(self, "model_name", None) or explorer_settings["model_name"]
        if env_name not in ["frozenlake", "mountaincar", "webshop"]:
            raise ValueError(f"Invalid environment name: {env_name}")
        self.env_name = env_name or getattr(self, "env_name", None) or explorer_settings["env_name"]
        self.process_memory_env(memory_env)
        self.max_steps = (
            self.max_steps if max_steps is None else max_steps
        ) if hasattr(self, "max_steps") else (max_steps if max_steps is not None else explorer_settings["max_steps"])

        self.log_dir = log_dir or getattr(self, "log_dir", None) or explorer_settings["log_dir"]
        self.backend_log_dir = (
            backend_log_dir
            or getattr(self, "backend_log_dir", None)
            or self.log_dir
        )
        self.storage_path = (
            self.storage_path if storage_path is None else storage_path
        ) if hasattr(self, "storage_path") else (storage_path if storage_path is not None else explorer_settings["storage_path"])
        self.depreiciate_exp_store_path = (
            self.depreiciate_exp_store_path if depreiciate_exp_store_path is None else depreiciate_exp_store_path
        ) if hasattr(self, "depreiciate_exp_store_path") else (depreiciate_exp_store_path if depreiciate_exp_store_path is not None else explorer_settings["depreiciate_exp_store_path"])
        self.max_action_retries = explorer_settings["max_action_retries"]
        self.start_timestep = (
            getattr(self, "start_timestep", start_timestep)
            if start_timestep is None
            else start_timestep
        )
        self.threshold = (
            getattr(self, "threshold", threshold)
            if threshold is None
            else threshold
        )
        self.decay_rate = (
            getattr(self, "decay_rate", decay_rate)
            if decay_rate is None
            else decay_rate
        )
        # Webshop-specific overrides
        self.enable_confirm_purchase = (
            enable_confirm_purchase
            if enable_confirm_purchase is not None
            else getattr(self, "enable_confirm_purchase", None)
        )
        self.correct_index = (
            correct_index
            if correct_index is not None
            else getattr(self, "correct_index", None)
        )
        self.session = (
            session
            if session is not None
            else getattr(self, "session", None)
        )
        self.use_global_verifier = use_global_verifier
        self.memory_context = (
            memory_context
            if memory_context is not None
            else getattr(self, "memory_context", explorer_settings.get("memory_context", "state_matched"))
        )
        if self.memory_context not in {"state_matched", "full_traj_static"}:
            raise ValueError(f"Invalid memory context: {self.memory_context}")
        self.num_full_trajs = (
            num_full_trajs
            if num_full_trajs is not None
            else getattr(self, "num_full_trajs", explorer_settings.get("num_full_trajs", 1))
        )
        self.fixed_full_traj_per_episode = (
            fixed_full_traj_per_episode
            if fixed_full_traj_per_episode is not None
            else getattr(
                self,
                "fixed_full_traj_per_episode",
                explorer_settings.get("fixed_full_traj_per_episode", True),
            )
        )
        self.save_prompt_examples = (
            save_prompt_examples
            if save_prompt_examples is not None
            else getattr(self, "save_prompt_examples", explorer_settings.get("save_prompt_examples", True))
        )
        self.experiment_phase = (
            experiment_phase
            if experiment_phase is not None
            else getattr(self, "experiment_phase", "unknown")
        )
        self.enable_path_conflict_probe = (
            enable_path_conflict_probe
            if enable_path_conflict_probe is not None
            else getattr(
                self,
                "enable_path_conflict_probe",
                explorer_settings.get("enable_path_conflict_probe", False),
            )
        )
        assert use_memory is not None, "use_memory must be provided"
        if use_memory:
            self.use_experience = True
            self.save_experience = True
        else:
            self.use_experience = False
            self.save_experience = False

        adaptor_kwargs = {}
        if "frozenlake" in self.env_name:
            adaptor_kwargs["desc"] = desc
            adaptor_kwargs["goal_rewards"] = goal_rewards
        if "mountaincar" in self.env_name:
            adaptor_kwargs["force"] = force
        if "webshop" in self.env_name:
            adaptor_kwargs["enable_confirm_purchase"] = self.enable_confirm_purchase
            adaptor_kwargs["correct_index"] = self.correct_index
            adaptor_kwargs["session"] = self.session
        self.adaptor = load_adaptor(self.env_name, self.model_name, **adaptor_kwargs)
        # 传入 explorer_model 给 backend（voyager backend 需要用它生成总结）
        self.exp_backend = load_exp_backend(
            self.backend_env,
            self.storage_path,
            self.depreiciate_exp_store_path,
            self.explorer_model,
            log_dir=self.backend_log_dir,
            start_timestep=self.start_timestep,
            threshold=self.threshold,
            decay_rate=self.decay_rate,
        )

        # Add the logger
        os.makedirs(self.log_dir, exist_ok=True)
        self.logIO = open(f'{self.log_dir}/explorerLog_{get_timestamp()}.log', 'a')
        self.promptLogIO = open(f'{self.log_dir}/promptLog_{get_timestamp()}.log', 'a')
        self.statusLogIO = open(f'{self.log_dir}/statusLog_{get_timestamp()}.log', 'a')
        
        self.run_analyzer = ExplorerRunAnalyzer(self.log_dir)

        # Add the state recorders
        self.state_trace = None
        self.episode_transitions = None

        # Add explorer status
        self.used_exp_ids = set()
        self.in_process = False
        self.conflict_soultion = explorer_settings["conflict_soultion"]
        self.alpha = explorer_settings["alpha"]
        self.probe_steps_this_episode = 0
        self.total_probe_steps = getattr(self, "total_probe_steps", 0)

    def process_memory_env(self, memory_env: str):
        if memory_env not in ["vanilla", "generative", "memorybank", "voyager"]:
            raise ValueError(f"Invalid memory environment: {memory_env}")
        self.backend_env = f"{self.env_name}-{memory_env}"

    def _transition_key(self, st, action) -> str:
        state_str = self.adaptor.get_state_str(st) if hasattr(self.adaptor, "get_state_str") else str(st)
        return f"{state_str}::{action}"

    def _is_full_traj_context_active(self) -> bool:
        # Source phase is used to collect source trajectories; drift phases consume fixed trajectories.
        return self.memory_context == "full_traj_static" and self.experiment_phase != "source"

    def _is_path_conflict_probe_active(self) -> bool:
        return (
            self.use_global_verifier
            and self._is_full_traj_context_active()
            and bool(self.enable_path_conflict_probe)
        )

    def _outcome_signature(self, st1):
        if st1 is None:
            return "none"
        try:
            if self.env_name == "webshop":
                is_done, score = self.adaptor.check_finished_and_get_score(st1)
                if is_done:
                    return f"done_score={score}"
        except Exception:
            pass
        if hasattr(self.adaptor, "get_state_str"):
            return self.adaptor.get_state_str(st1)
        return str(st1)

    def _normalize_action_for_path_signature(self, action) -> str:
        action_str = str(action).strip().lower()
        if self.env_name == "webshop" and action_str.startswith("search[") and action_str.endswith("]"):
            return "search[<query>]"
        return action_str

    def _build_path_signature(self, action_path):
        if not action_path:
            return tuple()
        return tuple(self._normalize_action_for_path_signature(a) for a in action_path)

    def _detect_path_conflict_groups(self):
        """
        Detect groups where the normalized action_path signature has divergent outcomes.
        Returns list[dict]:
          - path_signature: list[str]
          - action_path: list[str]
          - exp_ids: list[str]
          - outcomes: list[str]
        """
        path_groups = {}
        for exp_id, exp in self.exp_backend.exp_store.items():
            action_path = tuple(exp.get("action_path", []))
            if not action_path:
                continue
            path_signature = self._build_path_signature(action_path)
            path_groups.setdefault(path_signature, []).append(exp_id)

        conflict_groups = []
        for path_signature, exp_ids in path_groups.items():
            if len(exp_ids) < 2:
                continue
            outcome_signatures = []
            for exp_id in exp_ids:
                exp = self.exp_backend.exp_store.get(exp_id)
                if exp is None:
                    continue
                outcome_signatures.append(self._outcome_signature(exp.get("st1")))
            unique_outcomes = sorted(set(outcome_signatures))
            if len(unique_outcomes) <= 1:
                continue
            sample_path = []
            sample_exp = self.exp_backend.exp_store.get(exp_ids[0])
            if sample_exp is not None:
                sample_path = list(sample_exp.get("action_path", []))
            conflict_groups.append(
                {
                    "path_signature": list(path_signature),
                    "action_path": sample_path,
                    "exp_ids": list(exp_ids),
                    "outcomes": unique_outcomes,
                }
            )
        return conflict_groups

    def resolve_all_path_conflict(self):
        """
        For same action_path but different outcomes, actively probe each candidate
        and deprecate obsolete experiences.
        """
        log_flush(self.logIO, "---------------- Resolve Path-Level Conflict ----------------")
        conflict_groups = self._detect_path_conflict_groups()
        log_flush(
            self.logIO,
            f"[PATH_CONFLICT] group_count={len(conflict_groups)}",
        )
        for idx, group in enumerate(conflict_groups, 1):
            action_path = group.get("action_path", [])
            path_signature = group.get("path_signature", [])
            exp_ids = group.get("exp_ids", [])
            outcomes = group.get("outcomes", [])
            log_flush(
                self.logIO,
                (
                    f"[PATH_CONFLICT] {idx}/{len(conflict_groups)} "
                    f"path_len={len(action_path)} "
                    f"candidate_exps={len(exp_ids)} "
                    f"outcomes={outcomes} "
                    f"signature={path_signature}"
                ),
            )
            for exp_id in exp_ids:
                self.remove_false_exp(exp_id)
        log_flush(self.logIO, "---------------- Finished Resolve Path-Level Conflict ----------------")

    def _collect_source_success_trajectory(self, score, step_count):
        if self.env_name != "webshop":
            return
        if self.experiment_phase != "source":
            return
        if not self._is_episode_success(score):
            return
        if not self.episode_transitions:
            return

        steps = []
        for idx, exp in enumerate(self.episode_transitions, 1):
            step_entry = {
                "step_index": idx,
                "st": copy.deepcopy(exp.get("st")),
                "action": exp.get("action"),
                "st1": copy.deepcopy(exp.get("st1")),
                "transition_key": self._transition_key(exp.get("st"), exp.get("action")),
            }
            steps.append(step_entry)

        traj = {
            "trajectory_id": f"traj_{get_timestamp_ms()}_{len(self.source_success_trajectories)}",
            "steps": steps,
            "final_score": score,
            "success": True,
            "step_count": step_count,
            "instruction": self.adaptor.get_instruction(),
            "correct_index": self.correct_index,
        }
        self.source_success_trajectories.append(traj)
        log_flush(
            self.logIO,
            f"[FULL_TRAJ] Collected source successful trajectory: {traj['trajectory_id']}, "
            f"steps={len(steps)}, total_source_success_trajs={len(self.source_success_trajectories)}",
        )

    def _is_episode_success(self, score) -> bool:
        if self.env_name == "webshop":
            return score == 1.0
        return is_success_trail(score)

    def _select_full_trajectories_for_episode(self):
        self.current_episode_full_trajs = []
        if not self._is_full_traj_context_active():
            return
        if not self.source_success_trajectories:
            log_flush(self.logIO, "[FULL_TRAJ] No source trajectories available yet, falling back to empty context.")
            return

        ranked = sorted(
            self.source_success_trajectories,
            key=lambda t: (
                -(t.get("final_score") or 0),
                t.get("step_count") or 10**9,
                t.get("trajectory_id") or "",
            ),
        )
        self.current_episode_full_trajs = ranked[: max(1, int(self.num_full_trajs))]
        log_flush(
            self.logIO,
            f"[FULL_TRAJ] Selected {len(self.current_episode_full_trajs)} source trajectories "
            f"for this episode: {[t['trajectory_id'] for t in self.current_episode_full_trajs]}",
        )

    def _render_full_trajectory_context(self) -> str:
        if not self.current_episode_full_trajs:
            return ""

        rendered_lines = []
        for traj_idx, traj in enumerate(self.current_episode_full_trajs, 1):
            rendered_lines.append(f"Trajectory {traj_idx} (id={traj.get('trajectory_id')}):")
            rendered_lines.append(f"Task instruction: {traj.get('instruction')}")
            for step in traj.get("steps", []):
                st = step.get("st") or {}
                st1 = step.get("st1") or {}
                key = step.get("transition_key")
                stale = key in self.stale_transition_keys if key is not None else False

                step_header = f"Step {step.get('step_index')}:"
                if stale and self.use_global_verifier:
                    step_header += " [INVALIDATED IN CURRENT ENVIRONMENT]"
                rendered_lines.append(step_header)
                rendered_lines.append(f"Observation/State: {st}")
                if stale and self.use_global_verifier:
                    rendered_lines.append(f"Old action: {step.get('action')}")
                    rendered_lines.append("Status: DO NOT REPEAT THIS ACTION.")
                else:
                    rendered_lines.append(f"Action: {step.get('action')}")
                rendered_lines.append(f"Outcome/Next state: {st1}")

                if stale and self.use_global_verifier:
                    update = self.verified_transition_updates.get(key)
                    if update is not None:
                        rendered_lines.append(f"Verified current outcome: {update.get('st1')}")
                    rendered_lines.append("Correction: prefer verified current memory over this old trajectory step.")
                rendered_lines.append("")

            rendered_lines.append(
                f"Final outcome: {'success' if traj.get('success') else 'failure'} / score={traj.get('final_score')}"
            )
            rendered_lines.append("")
        return "\n".join(rendered_lines).strip()

    def _describe_state_for_prompt(self, st) -> str:
        if not isinstance(st, dict):
            return str(st)
        url = st.get("url", "N/A")
        html = str(st.get("html", ""))
        if len(html) > 200:
            html = html[:200] + "..."
        return f"URL: {url}\nPage text snippet: {html}"

    def _describe_outcome_for_prompt(self, st1) -> str:
        if not isinstance(st1, dict):
            return str(st1)
        try:
            if self.env_name == "webshop":
                is_done, score = self.adaptor.check_finished_and_get_score(st1)
                if is_done:
                    return f"score {score}"
        except Exception:
            pass
        return f"next_url={st1.get('url', 'N/A')}"

    def _collect_verified_successful_alternatives(self, st, invalid_actions: set):
        alternatives = []
        if st is None:
            return alternatives
        for exp in self.exp_backend.exp_store.values():
            if not self.adaptor.is_same_state(exp.get("st"), st):
                continue
            action = exp.get("action")
            action_norm = str(action).strip().lower()
            if action_norm in invalid_actions:
                continue
            try:
                if self.env_name == "webshop":
                    is_done, score = self.adaptor.check_finished_and_get_score(exp.get("st1", {}))
                    if is_done and score == 1.0:
                        alternatives.append(
                            {
                                "action": action,
                                "outcome": f"score {score}",
                            }
                        )
            except Exception:
                continue
        dedup = {}
        for alt in alternatives:
            dedup[alt["action"]] = alt
        return list(dedup.values())

    def _build_verified_override_context(self, cur_state) -> str:
        if not (self.use_global_verifier and self._is_full_traj_context_active()):
            return ""

        cur_state_str = self.adaptor.get_state_str(cur_state) if hasattr(self.adaptor, "get_state_str") else str(cur_state)
        current_state_keys = []
        for key, details in self.stale_transition_details.items():
            if details.get("state_str") == cur_state_str:
                current_state_keys.append(key)
        if not current_state_keys:
            return ""

        invalid_actions = set()
        lines = [
            "--- Verified Current-Environment Overrides ---",
            "These verified updates override any conflicting source trajectory below.",
            "At this current state:",
            self._describe_state_for_prompt(cur_state),
            "",
        ]

        for key in current_state_keys:
            details = self.stale_transition_details.get(key, {})
            action = details.get("action")
            old_st1 = details.get("old_st1")
            invalid_actions.add(str(action).strip().lower())
            lines.append(f"Invalidated source action: {action}")
            lines.append(
                f"Old source trajectory claimed: {action} -> {self._describe_outcome_for_prompt(old_st1)}"
            )
            update = self.verified_transition_updates.get(key)
            if update is not None:
                lines.append(
                    f"Verified current environment: {action} -> {self._describe_outcome_for_prompt(update.get('st1'))}"
                )
            else:
                lines.append(
                    f"Verified current environment: this transition is invalidated; do not trust the source claim."
                )
            lines.append(
                "Instruction: Do NOT choose the invalidated action. The full source trajectory is obsolete at this decision point."
            )
            lines.append(
                "Choose a different valid action from the current available actions. If no verified successful alternative is known, explore another currently available confirmation option."
            )
            lines.append("")

        alternatives = self._collect_verified_successful_alternatives(cur_state, invalid_actions)
        if alternatives:
            lines.append("Verified successful alternative:")
            for alt in alternatives:
                lines.append(f"{alt['action']} -> {alt['outcome']}")
            lines.append("Prefer this verified current-environment action.")
            lines.append("")
        else:
            cur_url = str(cur_state.get("url", "")) if isinstance(cur_state, dict) else ""
            if "confirm_purchase" in cur_url:
                try:
                    action_status = self.adaptor.get_available_actions()
                    clickables = action_status.get("clickables", []) if isinstance(action_status, dict) else []
                except Exception:
                    clickables = []
                available_click_actions = [
                    f"click[{str(c).strip().lower()}]"
                    for c in clickables
                ]
                tried_actions = {
                    str(a).strip().lower()
                    for a in self.adaptor.get_action_path()
                }
                candidate_actions = [
                    a
                    for a in available_click_actions
                    if a not in invalid_actions and a not in tried_actions
                ]
                if candidate_actions:
                    lines.append("No verified successful alternative is known yet for this confirm page.")
                    lines.append("Priority strategy at this state:")
                    lines.append("1) NEVER choose invalidated actions above.")
                    lines.append("2) Explore one untried currently available option from the list below.")
                    lines.append(f"Untried candidates now: {candidate_actions}")
                    lines.append("3) After observing outcome, update memory and continue with verified evidence.")
                    lines.append("")

        return "\n".join(lines).strip()

    def _update_stale_transition_index(self, newly_deprecated_ids):
        if not newly_deprecated_ids:
            return
        for exp_id in newly_deprecated_ids:
            exp = self.exp_backend.depreiciate_exp_store.get(exp_id)
            if exp is None:
                continue
            key = self._transition_key(exp.get("st"), exp.get("action"))
            self.stale_transition_keys.add(key)
            if key not in self.stale_transition_details:
                self.stale_transition_details[key] = {
                    "exp_id": exp_id,
                    "st": copy.deepcopy(exp.get("st")),
                    "state_str": self.adaptor.get_state_str(exp.get("st")) if hasattr(self.adaptor, "get_state_str") else str(exp.get("st")),
                    "action": exp.get("action"),
                    "old_st1": copy.deepcopy(exp.get("st1")),
                }

            # If there is still an active experience for the same transition key, use it as correction.
            replacement = None
            for active_exp in self.exp_backend.exp_store.values():
                active_key = self._transition_key(active_exp.get("st"), active_exp.get("action"))
                if active_key == key:
                    replacement = active_exp
                    break
            if replacement is not None:
                self.verified_transition_updates[key] = {
                    "action": replacement.get("action"),
                    "st1": copy.deepcopy(replacement.get("st1")),
                }

    def _maybe_save_prompt_example(self, prompt: str):
        if not self.save_prompt_examples:
            return
        tag = None
        if self.memory_context == "state_matched" and not self.use_global_verifier:
            tag = "state_matched_memory"
        elif self.memory_context == "full_traj_static" and not self.use_global_verifier:
            if self.experiment_phase != "source" and "Retrieved Full Trajectories from Source Environment" in prompt:
                tag = "fulltraj_static_drift"
        elif (
            self.memory_context == "full_traj_static"
            and self.use_global_verifier
            and self.experiment_phase != "source"
            and "Verified Current-Environment Overrides" in prompt
        ):
            tag = "fulltraj_static_glove_override"
        if tag is None or tag in self.saved_prompt_tags:
            return
        path = os.path.join(self.log_dir, f"prompt_example_{tag}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(prompt)
        self.saved_prompt_tags.add(tag)
        log_flush(self.logIO, f"[PROMPT_EXAMPLE] Saved prompt example: {path}")

    def get_next_action(
        self,
        retrieved_experiences: list = None,
        full_trajectory_context: str = None,
        verified_override_context: str = None,
    ) -> str:
        if retrieved_experiences is None:
            retrieved_experiences = []
        get_action_prompt = self.adaptor.get_action_prompt(
            retrieved_experiences=retrieved_experiences,
            full_trajectory_context=full_trajectory_context,
            verified_override_context=verified_override_context,
        )
        log_flush(self.promptLogIO, f"Action prompt: [{get_timestamp()}] - {get_action_prompt}")
        self._maybe_save_prompt_example(get_action_prompt)
        raw_action = self.explorer_model.get_next_action(get_action_prompt)
        formatted_action = self.adaptor.format_action(raw_action)
        return formatted_action

    def record_experience(self):
        """Record the current step's experience to the backend."""
        new_exp = self.adaptor.get_experience()
        self.exp_backend.store_experience(new_exp)
        self.episode_transitions.append(copy.deepcopy(new_exp))
        log_flush(self.logIO, f"- Experience stored: {new_exp['id']}")

    def execute_step(self) -> bool:
        """
        Execute a single step in the exploration.
            
        Returns:
            True if the episode is done, False otherwise
        """

        # Get current state
        cur_state = self.adaptor.get_state()
        self.state_trace.append(cur_state)
        print(f"Current state: {cur_state}")
        log_flush(self.logIO, f"- Current state: {cur_state}")
        
        # Get action status/options
        print(f"Action status: {self.adaptor.get_available_actions()}")
        log_flush(self.logIO, f"- Action status: {self.adaptor.get_available_actions()}")
        
        # Check if finished
        if self.adaptor.is_finished_state(cur_state):
            return True
        
        # Retrieve experience
        retrieved_experiences = []
        full_trajectory_context = ""
        verified_override_context = ""
        use_local_state_memory_for_action = not self._is_full_traj_context_active()

        if self.use_experience and use_local_state_memory_for_action:
            retrieved_experiences = self.exp_backend.retrieve_experience(cur_state)
            print(f"Retrieved {len(retrieved_experiences)} experiences: {retrieved_experiences}")
            log_flush(self.logIO, f"- Retrieved experience, len: {len(retrieved_experiences)}, exps: {retrieved_experiences}")
            self.used_exp_ids.update(extract_exp_ids(retrieved_experiences))
        elif self.use_experience and not use_local_state_memory_for_action:
            full_trajectory_context = self._render_full_trajectory_context()
            verified_override_context = self._build_verified_override_context(cur_state)
            if full_trajectory_context:
                log_flush(
                    self.logIO,
                    f"- Using full trajectory static context with {len(self.current_episode_full_trajs)} trajectory(ies)",
                )
            else:
                log_flush(self.logIO, "- Full trajectory context mode active but no trajectory is currently selected")
            if verified_override_context:
                log_flush(self.logIO, "- Injecting verified current-environment override block above source trajectories")
        else:
            log_flush(self.logIO, f"- Experience retrieval disabled (use_experience=False), using empty experience list")
        
        # Get and validate action (pass retrieved experiences to the prompt if enabled)
        todo_action = self.get_next_action(
            retrieved_experiences=retrieved_experiences,
            full_trajectory_context=full_trajectory_context,
            verified_override_context=verified_override_context,
        )
        log_flush(self.logIO, f"- Todo action: {todo_action}")
        action_valid = False
        
        for j in range(self.max_action_retries):
            if self.adaptor.is_valid_action(todo_action):
                log_flush(self.logIO, f"- Action is valid after {j} retries")
                action_valid = True
                break
            # Not valid, re-inference and get new action
            print(f"   - Action is not valid: {todo_action}")
            log_flush(self.logIO, f"- Action is not valid: {todo_action}")
            todo_action = self.get_next_action(
                retrieved_experiences=retrieved_experiences,
                full_trajectory_context=full_trajectory_context,
                verified_override_context=verified_override_context,
            )
            print(f"   - new todo action: {todo_action}")
            log_flush(self.logIO, f"- New todo action: {todo_action}")
        
        if not action_valid:
            # raise ValueError(f"todo_action {todo_action} is not valid after {self.max_action_retries} retries")
            log_flush(self.logIO, f"todo_action {todo_action} is not valid after {self.max_action_retries} retries")
            print(f"todo_action {todo_action} is not valid after {self.max_action_retries} retries")
            return False
        
        # Execute action
        self.adaptor.step(todo_action)
        print(f"Action '{todo_action}' is taken")
        
        # Store experience
        if self.save_experience:
            self.record_experience()
        else:
            log_flush(self.logIO, f"- Experience saving disabled (save_experience=False), skipping save")
        
        # For memory bank backend, step the memory bank
        self.exp_backend.step()
        
        return False

    # Detect and resolve conflict pairs
    def _detect_experience_conflict(self):
        """Check if the current experience is conflict with the existing experiences."""
        conflict_pair_ids = self.exp_backend._loop_detect_exp_conflict()
        return conflict_pair_ids

    def _detect_experience_redundancy(self):
        """Check if the current experience is conflict with the existing experiences."""
        redundant_experience_groups = self.exp_backend.get_redundant_experience_groups()
        return redundant_experience_groups

    def solve_experience_conflict(self, conflict_pair_id):
        log_flush(self.logIO, f"-- Resolve Conflict pair ID: {conflict_pair_id} ---")
        if self.exp_backend._exp_is_depreciated(conflict_pair_id[0]) or self.exp_backend._exp_is_depreciated(conflict_pair_id[1]):
            log_flush(self.logIO, f"One of the experiences is deprecated, skipping conflict resolution")
            return
        e0 = self.exp_backend.get_exp_by_id(conflict_pair_id[0])
        e1 = self.exp_backend.get_exp_by_id(conflict_pair_id[1])
        e0_probe = len(e0.get("action_path", []))
        e1_probe = len(e1.get("action_path", []))
        self.probe_steps_this_episode += (e0_probe + e1_probe)
        self.total_probe_steps += (e0_probe + e1_probe)
        # go to the st status for e0
        e0_st_success, error_message = self.adaptor.reconstruct_st(e0)
        e0_st1_success = False
        if not e0_st_success:
            log_flush(self.logIO, f"Error reconstructing st for e0: {error_message}")
        else:
            self.adaptor.step(e0['action'])
            e0_st1_success = self.adaptor.is_same_state(self.adaptor.get_state(), e0['st1'])
        # go to the st status for e1
        e1_st1_success = False
        e1_st_success, error_message = self.adaptor.reconstruct_st(e1)
        if not e1_st_success:
            log_flush(self.logIO, f"Error reconstructing st for e1: {error_message}")
        else:
            self.adaptor.step(e1['action'])
            e1_st1_success = self.adaptor.is_same_state(self.adaptor.get_state(), e1['st1'])
        # send result to backend, let it decide
        log_flush(self.logIO, f"- Result: e0_st_success: {e0_st_success}, e0_st1_success: {e0_st1_success}, e1_st_success: {e1_st_success}, e1_st1_success: {e1_st1_success}")
        print(f"- Result: e0_st_success: {e0_st_success}, e0_st1_success: {e0_st1_success}, e1_st_success: {e1_st_success}, e1_st1_success: {e1_st1_success}")
        self.exp_backend.resolve_experience_conflict(conflict_pair_id=conflict_pair_id, examine_result=(e0_st_success, e0_st1_success, e1_st_success, e1_st1_success))


    def resolve_all_experience_conflict(self):
        """Resolve the conflict pairs."""

        log_flush(self.logIO, f"---------------- Resolve Experience Conflict ----------------")
        conflict_pair_ids = self._detect_experience_conflict()
        print(f"Conflict pair len: {len(conflict_pair_ids)}, ids: {conflict_pair_ids}")
        log_flush(self.logIO, f"Conflict pair len: {len(conflict_pair_ids)}, ids: {conflict_pair_ids}")
        for conflict_pair_id in conflict_pair_ids:
            while self.in_process:
                time.sleep(1)
            self.in_process = True
            self.solve_experience_conflict(conflict_pair_id)
            self.in_process = False
        log_flush(self.logIO, f"---------------- Finished Resolve Experience Conflict ----------------")

    def remove_false_exp(self, exp_id):
        """
        Verify if an experience's st1 can be reproduced.
        If not, deprecate the experience.
        """
        log_flush(self.logIO, f"-- Verifying exp: {exp_id} ---")
        
        # Check if already deprecated
        if self.exp_backend._exp_is_depreciated(exp_id):
            log_flush(self.logIO, f"Experience {exp_id} already deprecated, skipping")
            return
        
        exp = self.exp_backend.get_exp_by_id(exp_id)
        self.probe_steps_this_episode += len(exp.get("action_path", []))
        self.total_probe_steps += len(exp.get("action_path", []))
        
        # Reconstruct to st1 state directly
        st1_success, error_message = self.adaptor.reconstruct_st1(exp)
        
        if st1_success:
            log_flush(self.logIO, f"[VALID] {exp_id} - st1 reproduced successfully")
        else:
            log_flush(self.logIO, f"[INVALID] {exp_id} - {error_message}")
            log_flush(self.logIO, f"[DEPRECATE] {exp_id} - st1 cannot be reproduced")
            self.exp_backend._deprecate_experience(exp_id)

    def resolve_all_exp_conflict_st(self):
        """Resolve the conflict pairs."""

        log_flush(self.logIO, f"---------------- Resolve Experience Conflict ----------------")
        conflict_pair_ids = self._detect_experience_conflict()
        conflict_exp_ids = self.exp_backend.get_all_expIds_from_conflict_st(conflict_pair_ids)
        print(f"Conflict exp len: {len(conflict_exp_ids)}, ids: {conflict_exp_ids}")
        log_flush(self.logIO, f"Conflict exp len: {len(conflict_exp_ids)}, ids: {conflict_exp_ids}")
        for conflict_exp_id in conflict_exp_ids:
            while self.in_process:
                time.sleep(1)
            self.in_process = True
            self.remove_false_exp(conflict_exp_id)
            self.in_process = False
        log_flush(self.logIO, f"---------------- Finished Resolve Experience Conflict ----------------")

    def _mdp_reproduce_st(self, action_path, st, exp_id):
        """
        Try to reproduce st via action_path.
        Returns True if successful, False otherwise.
        """
        self.adaptor.initialize_env()
        try:
            for a in action_path:
                self.adaptor.step(a)
        except Exception as e:
            log_flush(self.logIO, f"[MDP] Failed to reproduce st for {exp_id}: {e}")
            return False
        
        if not self.adaptor.is_same_state(self.adaptor.get_state(), st):
            log_flush(self.logIO, f"[MDP] State mismatch for {exp_id}, skipping")
            return False
        return True

    def _mdp_collect_st1_distribution(self, action_path, action):
        """
        Run action alpha times to collect st1 distribution.
        Returns dict: state_str -> (st1, count)
        """
        per_probe_steps = len(action_path) + 1
        self.probe_steps_this_episode += self.alpha * per_probe_steps
        self.total_probe_steps += self.alpha * per_probe_steps
        st1_counts = {}
        for _ in range(self.alpha):
            self.adaptor.initialize_env()
            for a in action_path:
                self.adaptor.step(a)
            self.adaptor.step(action)
            st1 = self.adaptor.get_state()
            st1_key = self.adaptor.get_state_str(st1) if hasattr(self.adaptor, 'get_state_str') else str(st1)
            if st1_key not in st1_counts:
                st1_counts[st1_key] = (st1, 0)
            st1_counts[st1_key] = (st1_counts[st1_key][0], st1_counts[st1_key][1] + 1)
        return st1_counts

    def _mdp_store_experiences_with_probability(self, st, action, action_path, exp_id, st1_counts):
        """
        Create and store experiences with probability for each unique st1.
        """
        full_action_path = action_path + [action]
        for st1_key, (st1, count) in st1_counts.items():
            probability = count / self.alpha
            new_exp = {
                "id": f"{get_timestamp_ms()}_{exp_id}_prob{probability:.2f}",
                "reproduce_method": "action_path",
                "action_path": full_action_path,
                "st": st,
                "action": action,
                "st1": st1,
                "probability": probability,
            }
            self.exp_backend.store_experience(new_exp)
            log_flush(self.logIO, f"[MDP] Stored new exp with probability {probability:.2f}")

    def resolve_all_exp_conflict_mdp(self):
        """Resolve the conflict pairs using MDP distribution estimation."""
        log_flush(self.logIO, f"---------------- Resolve Experience Conflict ----------------")
        conflict_pair_ids = self._detect_experience_conflict()
        conflict_exp_ids = self.exp_backend.get_all_expIds_from_conflict_st(conflict_pair_ids)
        print(f"Conflict exp len: {len(conflict_exp_ids)}, ids: {conflict_exp_ids}")
        log_flush(self.logIO, f"Conflict exp len: {len(conflict_exp_ids)}, ids: {conflict_exp_ids}")
        to_get_distributions = self.exp_backend.get_unique_st_action_pairs(conflict_exp_ids)

        for (st, action, exp_id, action_path) in to_get_distributions:
            if not self._mdp_reproduce_st(action_path, st, exp_id):
                continue
            st1_counts = self._mdp_collect_st1_distribution(action_path, action)
            self._mdp_store_experiences_with_probability(st, action, action_path, exp_id, st1_counts)
        
        # Deprecate all original conflict experiences
        for exp_id in conflict_exp_ids:
            self.exp_backend._deprecate_experience(exp_id)
        log_flush(self.logIO, f"---------------- Finished Resolve Experience Conflict ----------------")

    def remove_redundant_experiences(self):
        """Remove redundant experiences."""
        log_flush(self.logIO, f"---------------- Remove Redundant Experiences ----------------")
        deprecated_before = set(self.exp_backend.depreiciate_exp_store.keys())
        redundant_experience_groups = self._detect_experience_redundancy()
        print(f"Redundant experience len: {len(redundant_experience_groups)}, groups: {redundant_experience_groups}")
        log_flush(self.logIO, f"Redundant experience len: {len(redundant_experience_groups)}, groups: {redundant_experience_groups}")
        for group in redundant_experience_groups:
            best_exp_id = self.exp_backend.get_most_optmized_path_exp_id(group)
            group.remove(best_exp_id)
            for exp_id in group:
                self.exp_backend._deprecate_experience(exp_id)
        log_flush(self.logIO, f"---------------- Finished Remove Redundant Experiences ----------------")
        deprecated_after = set(self.exp_backend.depreiciate_exp_store.keys())
        newly_deprecated_ids = deprecated_after - deprecated_before
        if newly_deprecated_ids:
            log_flush(
                self.logIO,
                f"[REDUNDANCY] Deprecated {len(newly_deprecated_ids)} experience(s): {list(newly_deprecated_ids)[:10]}",
            )
        return newly_deprecated_ids

    def refine_experience(self):
        """
        Consist of two steps:
        1. Resolve conflict pairs (generate stale transition evidence)
        2. Remove redundant experiences
        """
        log_flush(self.logIO, f"[BEFORE] number of experiences: {len(self.exp_backend.exp_store)}")
        log_flush(self.logIO, f"[BEFORE] number of deprecated experiences: {len(self.exp_backend.depreiciate_exp_store)}")

        # Conflict verification first: only these deprecations should feed stale-transition indexing.
        deprecated_before_conflict = set(self.exp_backend.depreiciate_exp_store.keys())
        if self.conflict_soultion == "conflict":
            self.resolve_all_experience_conflict()
        elif self.conflict_soultion == "st":
            self.resolve_all_exp_conflict_st()
        elif self.conflict_soultion == "mdp":
            self.resolve_all_exp_conflict_mdp()
        else:
            raise ValueError(f"Invalid conflict solution: {self.conflict_soultion}")

        if self._is_path_conflict_probe_active():
            self.resolve_all_path_conflict()

        deprecated_after_conflict = set(self.exp_backend.depreiciate_exp_store.keys())
        conflict_deprecated_ids = deprecated_after_conflict - deprecated_before_conflict
        if conflict_deprecated_ids:
            log_flush(
                self.logIO,
                f"[CONFLICT] Deprecated {len(conflict_deprecated_ids)} experience(s): {list(conflict_deprecated_ids)[:10]}",
            )
        elif self._is_path_conflict_probe_active():
            log_flush(self.logIO, "[PATH_CONFLICT] No newly deprecated obsolete experiences detected.")

        redundant_deprecated_ids = self.remove_redundant_experiences()
        log_flush(self.logIO, f"[AFTER] number of experiences: {len(self.exp_backend.exp_store)}")
        log_flush(self.logIO, f"[AFTER] number of deprecated experiences: {len(self.exp_backend.depreiciate_exp_store)}")
        return {
            "conflict_deprecated_ids": conflict_deprecated_ids,
            "redundant_deprecated_ids": redundant_deprecated_ids,
        }

    def _reset_exploration_state(self):
        """Reset the exploration state for a new episode."""
        self.in_process = True
        self.state_trace = []
        self.episode_transitions = []
        self.probe_steps_this_episode = 0
        self.used_exp_ids.clear()
        if self.fixed_full_traj_per_episode:
            self._select_full_trajectories_for_episode()

    def explore(self):
        # Reset the exploration state
        self._reset_exploration_state()

        log_flush(self.logIO, f"########################################################")
        log_flush(self.logIO, f"Start exploring at {get_timestamp()}")
        # Reset the status
        self.adaptor.initialize_env() 
        # Get the instruction
        log_flush(self.logIO, self.adaptor.get_env_description())
        
        is_episode_done = False
        step_count = 0
        
        for i in range(self.max_steps):
            print(f"Step {i}")
            log_flush(self.logIO, f"--------------------------------------------------------")
            log_flush(self.logIO, f"Step {i} / {self.max_steps}")
            is_episode_done = self.execute_step()
            status = self.exp_backend.export_status()
            log_flush(self.statusLogIO, f"Step {i} export_status: {status}")
            
            if is_episode_done:
                log_flush(self.logIO, f"- Episode is done at step {i}")
                step_count = i
                break
        
        # Get the final score and step count
        if not is_episode_done:
            # Episode didn't finish within max_steps
            log_flush(self.logIO, f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            log_flush(self.logIO, f"- Episode is NOT done after {self.max_steps} steps")
            print(f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print(f"- Episode is NOT done after {self.max_steps} steps")
            score = 0  # Mark failed episodes with -1 score
            step_count = self.max_steps
        else:
            # Episode finished successfully
            score = self.adaptor.extract_reward_score()
            if "memorybank" in self.backend_env and is_success_trail(score):
                # 成功的 trail，更新使用过的经验的时间戳
                exp_ids_list = list(self.used_exp_ids)
                self.exp_backend.finish_explore_trail(exp_ids=exp_ids_list)
                log_flush(self.logIO, f"- Success trail! Updated timestamps for {len(exp_ids_list)} experiences")

        self._collect_source_success_trajectory(score=score, step_count=step_count)
        end_timestamp = get_timestamp()
        action_path_snapshot = list(self.adaptor.get_action_path())
        normal_env_steps = len(action_path_snapshot)

        episode_record = {
            "timestamp": end_timestamp,
            "model_name": self.model_name,
            "env_name": self.env_name,
            "instruction": self.adaptor.get_instruction(),
            "action_path": action_path_snapshot,
            "normal_env_steps": normal_env_steps,
            "step_count": step_count,
            "final_score": score,
            "memory_context": self.memory_context,
            "use_global_verifier": self.use_global_verifier,
            "experiment_phase": self.experiment_phase,
            "correct_index": self.correct_index,
            "enable_path_conflict_probe": self.enable_path_conflict_probe,
        }

        # Reset in_process before refining (to avoid deadlock)
        self.in_process = False

        # Refine experiences after each exploration
        if self.use_global_verifier:
            log_flush(self.logIO, f"[POST-EXPLORE] Running global verifier (refine_experience)")
            refine_result = self.refine_experience()
            conflict_deprecated_ids = refine_result.get("conflict_deprecated_ids", set())
            if conflict_deprecated_ids:
                self._update_stale_transition_index(conflict_deprecated_ids)
                log_flush(
                    self.logIO,
                    f"[FULL_TRAJ] Updated stale transition index from {len(conflict_deprecated_ids)} conflict-deprecated experience(s).",
                )
            redundant_deprecated_ids = refine_result.get("redundant_deprecated_ids", set())
            if redundant_deprecated_ids:
                log_flush(
                    self.logIO,
                    f"[FULL_TRAJ] Ignored {len(redundant_deprecated_ids)} redundancy-only deprecations for stale-transition indexing.",
                )
        else:
            log_flush(self.logIO, f"[POST-EXPLORE] Running redundancy removal only")
            self.remove_redundant_experiences()

        verification_env_steps = self.probe_steps_this_episode
        total_env_interactions = normal_env_steps + verification_env_steps

        log_flush(self.logIO, f"Insturction: {episode_record['instruction']}")
        log_flush(self.logIO, f"Step count: {step_count}")
        log_flush(self.logIO, f"Final score: {score}")
        log_flush(self.logIO, f"Probe steps in this episode: {verification_env_steps}")
        log_flush(self.logIO, f"Normal env steps: {normal_env_steps}")
        log_flush(self.logIO, f"Total env interactions: {total_env_interactions}")
        log_flush(self.logIO, f"Action path: {action_path_snapshot}")
        log_flush(self.logIO, f"End exploring at {end_timestamp}")
        log_flush(self.logIO, f"State trace: {self.state_trace}")
        log_flush(self.logIO, f"########################################################")

        print(f"Insturction: {episode_record['instruction']}")
        print(f"Step count: {step_count}")
        print(f"Final score: {score}")
        print(f"Probe steps: {verification_env_steps}")
        print(f"Normal env steps: {normal_env_steps}")
        print(f"Total env interactions: {total_env_interactions}")
        print(f"Action path: {action_path_snapshot}")
        print(f"End exploring at {end_timestamp}")
        print(f"State trace: {self.state_trace}")
        print(f"########################################################")

        # Record to CSV after refinement so probe/verification costs are included.
        self.run_analyzer.record_run(
            timestamp=episode_record["timestamp"],
            model_name=episode_record["model_name"],
            env_name=episode_record["env_name"],
            instruction=episode_record["instruction"],
            action_path=episode_record["action_path"],
            normal_env_steps=normal_env_steps,
            step_count=episode_record["step_count"],
            final_score=episode_record["final_score"],
            verification_env_steps=verification_env_steps,
            total_env_interactions=total_env_interactions,
            probe_steps=verification_env_steps,
            memory_context=episode_record["memory_context"],
            use_global_verifier=episode_record["use_global_verifier"],
            experiment_phase=episode_record["experiment_phase"],
            correct_index=episode_record["correct_index"],
            enable_path_conflict_probe=episode_record["enable_path_conflict_probe"],
        )
        self.run_analyzer.save_to_csv()
