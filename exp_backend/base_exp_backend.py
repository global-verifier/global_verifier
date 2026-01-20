import json
import os
import itertools
from typing import Any, Dict, Iterable, List
from utils import get_timestamp
from .backend_config import base_backend_config
from utils import log_flush
from env_adaptors.base_env_adaptor import BaseEnvAdaptor
from .backend_config import mdp_config

class BaseExpBackend:
    def __init__(self, env_name: str, storage_path: str ="./storage/exp_store.json", depreiciate_exp_store_path: str ="./storage/depreiciate_exp_store.json", log_dir: str = None) -> None:
        self.env_name = env_name
        self.storage_path = storage_path
        self.depreiciate_exp_store_path = depreiciate_exp_store_path

        # Add the logger (must be created before _load_store() since it uses logIO)
        log_dir = log_dir or base_backend_config["log_dir"]
        os.makedirs(log_dir, exist_ok=True)
        self.logIO = open(f'{log_dir}/exp_backendLog_{get_timestamp()}.log', 'a')

        self.theta = mdp_config["theta"]
        
        self.exp_store = self._load_store(self.storage_path)
        self.depreiciate_exp_store = self._load_store(self.depreiciate_exp_store_path)
        if not self._is_valid_exp_store():
            raise ValueError(f"Invalid experience store, did not pass the validation.")

        # Check no overlap between stores
        self.check_stores_no_overlap()

    def _load_store(self, exp_storage_path):
        log_flush(self.logIO, f"########################################################")
        log_flush(self.logIO, f"Start loading {exp_storage_path} the store at {get_timestamp()}")
        if exp_storage_path is None:
            raise ValueError("storage_path is None, please provide a valid path.")

        # Start loading the store
        exp_store = {}
        try:
            storage_path = os.fspath(exp_storage_path)
        except TypeError as exc:
            raise TypeError("storage_path must be a path-like object or string.") from exc
        # Ensure parent directory exists
        storage_dir = os.path.dirname(storage_path)
        if storage_dir:
            os.makedirs(storage_dir, exist_ok=True)
        # Make sure point to a file a path for a new file to be created
        if os.path.isdir(storage_path):
            raise ValueError(f"Storage path '{storage_path}' is a directory; expected a file.")
        # If not exists, create a new file
        if not os.path.exists(storage_path):
            with open(storage_path, 'w') as file:
                json.dump({}, file)
            log_flush(self.logIO, f"Store not exists, creating a new one at {storage_path}, at {get_timestamp()}")
            return exp_store

        # Acutally exists, load the store
        with open(storage_path, 'r') as file:
            exp_store = json.load(file)
        log_flush(self.logIO, f"Successfully loaded the store, path: {storage_path}, size: {len(exp_store)}, at {get_timestamp()}")
        return exp_store

    def save_store(self) -> None:
        """
        Store the experience store to the storage path.
        """
        # Validate no overlap before saving
        self.check_stores_no_overlap()
        
        with open(self.storage_path, 'w') as file:
            json.dump(self.exp_store, file)
        log_flush(self.logIO, f"Save store, path: {self.storage_path}, size: {len(self.exp_store)}, at {get_timestamp()}")
        with open(self.depreiciate_exp_store_path, 'w') as file:
            json.dump(self.depreiciate_exp_store, file)
        log_flush(self.logIO, f"Save depreiciate store, path: {self.depreiciate_exp_store_path}, size: {len(self.depreiciate_exp_store)}, at {get_timestamp()}")

    def _loop_detect_exp_conflict(self):
        """
        Detect all the conflict pairs in the experience store.
        """
        log_flush(self.logIO, f"Loop detecting conflict pairs")
        conflict_pairs = []
        exp_ids = self.exp_store.keys()
        exp_id_combinations = list(itertools.combinations(exp_ids, 2))
        log_flush(self.logIO, f"Number of experience combinations: {len(exp_id_combinations)}")
        for i in range(len(exp_id_combinations)):
            exp_pair = exp_id_combinations[i]
            assert len(exp_pair) == 2
            log_flush(self.logIO, f"{i}/{len(exp_id_combinations)}: {exp_pair[0]} and {exp_pair[1]})")
            if self._has_conflict(self.exp_store[exp_pair[0]], self.exp_store[exp_pair[1]]):
                log_flush(self.logIO, f"Conflict pair detected: {exp_pair[0]} and {exp_pair[1]}")
                conflict_pairs.append(exp_pair)
        log_flush( self.logIO, f"Loop finish, num conflict pairs detected: {len(conflict_pairs)}")
        return conflict_pairs

    # Getters
    def get_exp_by_id(self, exp_id) -> dict:
        return self.exp_store[exp_id]

    # Validators
    def check_stores_no_overlap(self):
        """
        Check that exp_store and depreiciate_exp_store have no overlapping keys.
        
        Returns:
            True if no overlap, False otherwise
        
        Raises:
            ValueError if there are overlapping keys
        """
        exp_store_keys = set(self.exp_store.keys())
        depreiciate_store_keys = set(self.depreiciate_exp_store.keys())
        overlap = exp_store_keys & depreiciate_store_keys
        
        if overlap:
            error_msg = f"Found {len(overlap)} overlapping keys between exp_store and depreiciate_exp_store: {list(overlap)}"
            log_flush(self.logIO, f"ERROR: {error_msg}")
            raise ValueError(error_msg)
        log_flush(self.logIO, f"Store validation passed: No overlap between exp_store ({len(exp_store_keys)} items) and depreiciate_exp_store ({len(depreiciate_store_keys)} items)")

    def get_redundant_experience_groups(self) -> list:
        """Get the redundant experience ids."""
        log_flush(self.logIO, f"Loop detecting redundant experiences")
        redundant_experience_groups = []
        exp_ids = list(self.exp_store.keys())
        grouped_exp_ids = set()
        for i in range(len(exp_ids)):
            cur_redundant_group = set()
            cur_id = exp_ids[i]
            if cur_id in grouped_exp_ids:
                continue
            grouped_exp_ids.add(cur_id)
            cur_redundant_group.add(cur_id)
            for j in range(i+1, len(exp_ids)):
                test_id = exp_ids[j]
                if test_id in grouped_exp_ids:
                    continue
                if self._are_same_exp(self.exp_store[cur_id], self.exp_store[test_id]):
                    cur_redundant_group.add(cur_id)
                    cur_redundant_group.add(test_id)
                    grouped_exp_ids.add(test_id)
            if len(cur_redundant_group) > 1:
                redundant_experience_groups.append(cur_redundant_group)
        log_flush(self.logIO, f"Loop finish, num redundant experience groups detected: {len(redundant_experience_groups)}")
        return redundant_experience_groups

    # To be implemented in the subclass
    def _is_valid_exp(self, exp) -> bool:
        """
        Check if an experience is valid.
        """
        if not isinstance(exp, dict):
            return False
        for field, field_type in self.expected_fields.items():
            if field not in exp:
                return False
            if not isinstance(exp[field], field_type):
                return False
        return True


    def _is_valid_exp_store(self) -> bool:
        """
        Each experience should have
        - id: str
        - action_path: list[str]
        - st: dict
            - url: str
            - html_text: str
            # - action_status: dict
        - action: str
        - st1: dict
            - url: str
            - html_text: str
            # - action_status: dict
        """
        # Every experience should be valid
        for store in [self.exp_store, self.depreiciate_exp_store]:
            for exp_id in store.keys():
                exp = store[exp_id]
                # Id should match
                if exp_id != exp["id"]:
                    return False
                # Individual experience check
                if not self._is_valid_exp(exp):
                    return False
        return True

    def store_experience(self, exp):
        if not self._is_valid_exp(exp):
            raise ValueError(f"Invalid experience: {exp}")
        self.exp_store[exp["id"]] = exp
        self.save_store() # TODO: maybe should not save so frequent

    def get_exp_ids_by_state(self, st) -> list:
        """Get all exp id that have the same st (starting state)."""
        results = []
        for exp_id in self.exp_store.keys():
            exp = self.exp_store[exp_id]
            if BaseEnvAdaptor.two_states_equal(st, exp['st']):
                results.append(exp_id)
        return results

    def retrieve_experience_theta(self, state, theta: float) -> list:
        """
        Retrieve experiences that start from the same state.
        Filters out experiences with probability < theta.
        """
        results = []
        for exp_id in self.exp_store.keys():
            exp = self.exp_store[exp_id]
            if BaseEnvAdaptor.two_states_equal(state, exp['st']):
                # Skip if probability exists and is below theta
                if 'probability' in exp and exp['probability'] < theta:
                    continue
                results.append(exp)
        return results

    def get_conflict_states(self, conflict_pair_ids: list) -> list:
        """
        Get all unique st from the conflict pairs.
        Since conflicts have same st, we only need one from each pair.
        """
        unique_states = []
        for pair in conflict_pair_ids:
            exp = self.exp_store[pair[0]]  # Both have same st, just take first
            st = exp['st']
            # Check if already exists
            is_duplicate = any(
                BaseEnvAdaptor.two_states_equal(st, existing_st) 
                for existing_st in unique_states
            )
            if not is_duplicate:
                unique_states.append(st)
        return unique_states

    def get_all_expIds_from_conflict_st(self, conflict_pair_ids: list) -> list:
        """
        Get all experience ids that share the same states as the conflict pairs.
        1. Get all unique states from conflict pairs
        2. Get all exp ids at each state
        3. Return all unique exp ids
        """
        conflict_states = self.get_conflict_states(conflict_pair_ids)
        all_exp_ids = set()
        for st in conflict_states:
            exp_ids = self.get_exp_ids_by_state(st)
            all_exp_ids.update(exp_ids)
        return list(all_exp_ids)

    def get_unique_st_action_pairs(self, exp_ids: list) -> list:
        """
        Get all unique (st, action, exp_id, action_path) tuples. 
        For duplicate (st, action), keeps the exp_id with shortest action_path.
        """
        # key: (state_str, action) -> (st, action, exp_id, action_path)
        pair_map = {}
        for exp_id in exp_ids:
            exp = self.exp_store[exp_id]
            st, action = exp['st'], exp['action']
            action_path = exp['action_path']
            assert action == action_path[-1]
            action_path = action_path[:-1]
            key = (BaseEnvAdaptor.get_state_str(st), action)
            
            if key not in pair_map or len(action_path) < len(pair_map[key][3]):
                pair_map[key] = (st, action, exp_id, action_path)
        
        return list(pair_map.values())

    def _has_conflict(self, e1, e2) -> bool:
        return BaseEnvAdaptor.has_conflict(e1, e2)

    def _is_new_st1_conflict(self, new_exp, existing_exps: list) -> bool:
        """
        Check if a new experience's st1 is unseen for the same (st, action).
        This is a conflict in stochastic environments.
        """
        return BaseEnvAdaptor.is_new_st1_for_same_st_action(new_exp, existing_exps)

    def detect_new_st1_conflicts(self) -> list:
        """
        Detect experiences WITHOUT probability that conflict with known MDP distributions.
        
        A conflict is detected when:
        1. The experience has NO probability (raw observation)
        2. There exist experiences WITH probability for the same (st, action)
        3. The experience's st1 is NOT in the known st1 outcomes
        
        This allows:
        - Experiences WITH probability to coexist (they are valid MDP results)
        - New observations that match known distributions to pass
        - New observations with unseen st1 to trigger re-MDP
        
        Returns:
            List of experience IDs that have unseen st1 (conflicts)
        """
        log_flush(self.logIO, f"Detecting new st1 conflicts (stochastic, probability-aware)")
        conflict_exp_ids = []
        
        for exp_id, exp in self.exp_store.items():
            # Only check experiences WITHOUT probability
            if exp.get('probability') is not None:
                continue
            
            st, action, st1 = exp['st'], exp['action'], exp['st1']
            
            # Find all experiences WITH probability for the same (st, action)
            known_st1s = []
            for other_exp in self.exp_store.values():
                if (other_exp.get('probability') is not None and 
                    other_exp['st'] == st and 
                    other_exp['action'] == action):
                    known_st1s.append(other_exp['st1'])
            
            # If there are known MDP results, but current st1 is not among them → conflict
            if known_st1s and st1 not in known_st1s:
                log_flush(self.logIO, f"Conflict detected: {exp_id} has st1 not in known MDP distribution")
                conflict_exp_ids.append(exp_id)
        
        log_flush(self.logIO, f"Detected {len(conflict_exp_ids)} experiences with unseen st1")
        return conflict_exp_ids

    def resolve_experience_conflict(self, **kwargs):
        """
        Resolve the conflict between two experiences.
        
        Scenarios (9 cases based on 4 boolean flags):
        1. (T, T, T, T): Both reproducible - Non-deterministic behavior, keep both but log warning
        2. (T, T, T, F): e0 valid, e1 outdated - Deprecate e1
        3. (T, F, T, T): e0 outdated, e1 valid - Deprecate e0
        4. (T, F, T, F): Both outdated - Deprecate both
        5. (T, T, F, F): e0 valid, e1's st invalid - Deprecate e1
        6. (T, F, F, F): Both problematic - Deprecate both
        7. (F, F, T, T): e0's st invalid, e1 valid - Deprecate e0
        8. (F, F, T, F): Both problematic - Deprecate both
        9. (F, F, F, F): Both invalid - Deprecate both
        
        Decision logic:
        - If e0_st1_success and not e1_st1_success: deprecate e1
        - If e1_st1_success and not e0_st1_success: deprecate e0
        - If both st1 fail: deprecate both
        - If both st1 succeed: log warning (non-deterministic)
        """
        conflict_pair_id = kwargs['conflict_pair_id']
        examine_result = kwargs['examine_result']
        e0_st_success, e0_st1_success, e1_st_success, e1_st1_success = examine_result

        e0_id = conflict_pair_id[0]
        e1_id = conflict_pair_id[1]

        assert self._exp_exist(e0_id), f"Experience {e0_id} not found"
        assert self._exp_exist(e1_id), f"Experience {e1_id} not found"
        
        # If st False, depreciate
        if not e0_st_success:
            # 7, 8, 9
            self._deprecate_experience(e0_id)
        if not e1_st_success:
            # 5, 6, 9
            self._deprecate_experience(e1_id)
        
        # Set the id to None if depreciated
        if self._exp_is_depreciated(e0_id):
            log_flush(self.logIO, f"WARNING: Experience {e0_id} already in deprecated store")
            e0 = self.depreiciate_exp_store[e0_id]
        else:
            e0 = self.exp_store[e0_id]
        if self._exp_is_depreciated(e1_id):
            log_flush(self.logIO, f"WARNING: Experience {e1_id} already in deprecated store")
            e1 = self.depreiciate_exp_store[e1_id]
        else:
            e1 = self.exp_store[e1_id]

        # Assert conflict exists
        assert self._has_conflict(e0, e1)

        # Assert st1 can only be True if st is True
        if not e0_st_success and e0_st1_success:
            raise ValueError(f"Experience {e0_id} st is False but st1 is True")
        if not e1_st_success and e1_st1_success:
            raise ValueError(f"Experience {e1_id} st is False but st1 is True")
        
        # Cannot accept all True, has to depriate one
        if e0_st1_success and e1_st1_success:
            log_flush(self.logIO, f"WARNING: Non-deterministic behavior detected!")
            log_flush(self.logIO, f"  Both {e0_id} and {e1_id} are reproducible but lead to different st1")
            log_flush(self.logIO, f"  Cannot accept, report ERROR")
            raise ValueError(f"(T, T, T, T) All True, Non-deterministic behavior detected!")


        # Start checking st1
        if e0_st_success:
            if not e0_st1_success:
                self._deprecate_experience(e0_id)
        if e1_st_success:
            if not e1_st1_success:
                self._deprecate_experience(e1_id)

        log_flush(self.logIO, f"Conflict resolution completed for {e0_id} and {e1_id}")

    def _are_same_exp(self, e1, e2) -> bool:
        return BaseEnvAdaptor.are_same_exp(e1, e2)

    def get_most_optmized_path_exp_id(self, exp_id_group: set) -> str:
        """
        Given an iterable of experiences, return the ID whose action_path is shortest.
        """
        if not exp_id_group or len(exp_id_group) == 0:
            raise ValueError("exp_id_group is empty")

        best_id = None
        best_len = None
        for exp_id in exp_id_group:
            exp = self.exp_store[exp_id]
            action_path = exp.get("action_path")
            path_len = len(action_path)
            if best_len is None or path_len < best_len:
                best_id = exp_id
                best_len = path_len
        return best_id

    def _exp_exist(self, exp_id):
        return exp_id in self.exp_store or exp_id in self.depreiciate_exp_store

    def _exp_is_depreciated(self, exp_id):
        """Check if an experience is depreciated."""
        if exp_id in self.depreiciate_exp_store:
            assert exp_id not in self.exp_store
            return True
        return False
    
    def _deprecate_experience(self, exp_id):
        """Move an experience from exp_store to deprecated_exp_store."""
        if exp_id in self.exp_store and exp_id in self.depreiciate_exp_store:
            raise ValueError(f"Experience {exp_id} in both store and deprecated store")
        elif exp_id in self.depreiciate_exp_store:
            log_flush(self.logIO, f"  Experience {exp_id} already in deprecated store")
            return
        elif exp_id in self.exp_store:
            self.depreiciate_exp_store[exp_id] = self.exp_store[exp_id]
            self.depreiciate_exp_store[exp_id]['deprecated_at'] = get_timestamp()
            del self.exp_store[exp_id]
            log_flush(self.logIO, f"[DEPRECIATE] Experience {exp_id} moved to deprecated store")
            self.save_store()
        else:
            raise ValueError(f"Experience {exp_id} not found in in any store")

    def step(self):
        pass

    def export_status(self):
        return None

    def finish_explore_trail(self, **kwargs):
        """
        Finish a explore trail.
        """
        pass
