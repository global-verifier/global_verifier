import json

class BaseEnvAdaptor:
    def __init__(self, env_name, model_name):
        self.env_name = env_name
        self.model_name = model_name

    # Consultants
    def check_action_valid(self, action, available_actions):
        raise NotImplementedError

    # Modifiers
    def initialize_env(self):
        raise NotImplementedError

    def step(self):
        raise NotImplementedError

    def get_action_prompt(self, instruction: str, state: dict, available_actions: list) -> str:
        raise NotImplementedError

    def reconstruct_st(self, exp):
        """Reconstruct the state from the experience."""
        assert exp['action'] == exp['action_path'][-1]
        self.initialize_env()
        try:
            for i in range(len(exp['action_path']) - 1):
                action = exp['action_path'][i]
                self.step(action)
        except Exception as e:
            return False, e
        if self.get_state() != exp['st']:
            return False, f"Reconstructed state differs, expected: {exp['st']}, got: {self.get_state()}"
        return True, None

    def reconstruct_st1(self, exp):
        """Reconstruct the state from the experience."""
        assert exp['action'] == exp['action_path'][-1]
        self.initialize_env()
        try:
            for i in range(len(exp['action_path'])):
                action = exp['action_path'][i]
                self.step(action)
        except Exception as e:
            return False, e
        if self.get_state() != exp['st1']:
            return False, f"Reconstructed state differs, expected: {exp['st1']}, got: {self.get_state()}"
        return True, None

    def reconstruct_st1_detailed(self, exp):
        """
        Replay an experience and return a detailed verification result.

        Returns:
            {
                "status": "valid" | "invalid" | "replay_infeasible",
                "stage": str,
                "message": str | None,
                "observed_state": dict | None,
            }
        """
        assert exp['action'] == exp['action_path'][-1]
        self.initialize_env()
        try:
            for i in range(len(exp['action_path']) - 1):
                action = exp['action_path'][i]
                self.step(action)
        except Exception as e:
            return {
                "status": "replay_infeasible",
                "stage": "prefix_exception",
                "message": str(e),
                "observed_state": None,
            }

        current_state = self.get_state()
        if current_state != exp['st']:
            return {
                "status": "replay_infeasible",
                "stage": "st_mismatch",
                "message": f"Reconstructed state differs, expected: {exp['st']}, got: {current_state}",
                "observed_state": current_state,
            }

        try:
            self.step(exp['action'])
        except Exception as e:
            return {
                "status": "replay_infeasible",
                "stage": "action_exception",
                "message": str(e),
                "observed_state": None,
            }

        next_state = self.get_state()
        if next_state != exp['st1']:
            return {
                "status": "invalid",
                "stage": "st1_mismatch",
                "message": f"Reconstructed state differs, expected: {exp['st1']}, got: {next_state}",
                "observed_state": next_state,
            }

        return {
            "status": "valid",
            "stage": "success",
            "message": None,
            "observed_state": next_state,
        }

    def is_same_state(self, state1, state2):
        return state1 == state2

    def format_action(self, action):
        return action

    def get_probe_action_prompt(self, probe_context: dict):
        return self.get_action_prompt(retrieved_experiences=[], probe_context=probe_context)

    # Static
    @staticmethod
    def has_conflict(e1, e2) -> bool:
        """
        Check if two experiences have conflict.
        - if same st, action
            - different st1
        # == actually works for dict, did not know that before
        """
        if e1['st'] == e2['st'] and e1['action'] == e2['action']:
            if e1['st1'] != e2['st1']:
                return True
        return False

    @staticmethod
    def are_same_exp(e1, e2) -> bool:
        """
        Check if two experiences are the same.
        """
        return e1['st'] == e2['st'] and e1['action'] == e2['action'] and e1['st1'] == e2['st1']

    @staticmethod
    def get_state_str(state) -> str:
        # Use sort_keys=True to ensure consistent ordering regardless of key insertion order
        return json.dumps(state, ensure_ascii=False, sort_keys=True)

    @staticmethod
    def two_states_equal(state1, state2) -> bool:
        return BaseEnvAdaptor.get_state_str(state1) == BaseEnvAdaptor.get_state_str(state2)
