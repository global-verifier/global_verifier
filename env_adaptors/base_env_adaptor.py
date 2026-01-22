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

    def is_same_state(self, state1, state2):
        return state1 == state2

    def format_action(self, action):
        return action

    # Static
    @staticmethod
    def has_conflict(e1, e2) -> bool:
        """
        Check if two experiences have conflict.
        
        For stochastic environments:
        - Experiences WITH probability are valid MDP results, they don't conflict with each other
        - Only experiences WITHOUT probability can trigger conflict detection
        
        Conflict condition:
        - Both experiences have NO probability (raw observations)
        - Same st and action
        - Different st1
        """
        # Experiences with probability are valid MDP results, no conflict between them
        if e1.get('probability') is not None or e2.get('probability') is not None:
            return False
        
        # Original logic for experiences without probability
        if e1['st'] == e2['st'] and e1['action'] == e2['action']:
            if e1['st1'] != e2['st1']:
                return True
        return False

    @staticmethod
    def is_new_st1_for_same_st_action(new_exp, existing_exps: list) -> bool:
        """
        Check if a new experience's st1 is unseen for the same (st, action).
        
        In stochastic environments, the same (st, action) can lead to different st1.
        A new experience is considered a CONFLICT if:
        1. Same st and action as some existing experience
        2. The new st1 has NOT been seen before in existing experiences
        
        Args:
            new_exp: The new experience to check
            existing_exps: List of existing experiences to check against
            
        Returns:
            True if st1 is NEW (conflict), False if st1 already exists (no conflict)
        """
        new_st = new_exp['st']
        new_action = new_exp['action']
        new_st1 = new_exp['st1']
        
        # Find all existing st1 for the same (st, action)
        seen_st1s = []
        for exp in existing_exps:
            if exp['st'] == new_st and exp['action'] == new_action:
                seen_st1s.append(exp['st1'])
        
        # If no existing experience with same (st, action), no conflict
        if not seen_st1s:
            return False
        
        # Check if new_st1 is already in the seen st1s
        for st1 in seen_st1s:
            if st1 == new_st1:
                return False  # st1 already exists, no conflict
        
        # st1 is new and unseen - this is a conflict
        return True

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
