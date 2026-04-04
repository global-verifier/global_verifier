import sys
import os
import ast
import json
import gym
from .base_env_adaptor import BaseEnvAdaptor
from .env_config import webshop_config
from .adopter_util import (
    extract_visible_text,
    choose_format_full_prompt,
)
import re
import random
import urllib.parse
from utils import get_timestamp_ms
from .adaptor_prompt_factory import build_webshop_user_prompt, WEBSHOP_SYSTEM_PROMPT

_webshop_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'webshop')
_webshop_path = os.path.abspath(_webshop_path)
if _webshop_path not in sys.path:
    sys.path.insert(0, _webshop_path)

# Import module for side-effect registration in gym (WebAgentTextEnv-v0).
import web_agent_site.envs  # noqa: F401

SID_PLACEHOLDER = '<session_id>'
QUERY_PLACEHOLDER = '<query>'

class WebshopAdaptor(BaseEnvAdaptor):
    def __init__(self, env_name, model_name, enable_confirm_purchase=None, correct_index=1, session=None, epsilon=0.0):
        super().__init__(env_name, model_name)
        seed = webshop_config.get('random_seed')
        if seed is not None:
            random.seed(seed)
        self.epsilon = float(0.0 if epsilon is None else epsilon)
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be between 0.0 and 1.0, got {self.epsilon}")
        # choose the format_full_xxx_prompt function
        self.format_full_prompt = choose_format_full_prompt(model_name)

            
        # Prefer caller-provided overrides; fall back to webshop_config defaults
        self.enable_confirm_purchase = (
            enable_confirm_purchase
            if enable_confirm_purchase is not None
            else webshop_config.get('enable_confirm_purchase')
        )
        self.correct_index = correct_index
        self.session = (
            session
            if session is not None
            else webshop_config.get('session')
        )
        self.env = gym.make(
            webshop_config['id'],
            observation_mode = webshop_config['observation_mode'],
            num_products = webshop_config['num_products'],
            human_goals = webshop_config['human_goals'],
            enable_confirm_purchase = self.enable_confirm_purchase,
            correct_index = self.correct_index,
        )
        self.reproduce_method = "action_path"
        self.url_id = None
        self.instruction = None
        # history records
        self.st = None
        self.prev_action = None
        self.st1 = None
        self.action_path = []

    # Getters
    def get_env_description(self):
        return f"""-----
Init new environment:
[ENV] Webshop
[EPSILON]: {self.epsilon}
[URL ID]: {self.url_id}
[INSTRUCTION]: {self.instruction}
-----"""
    
    def get_instruction(self):
        return self.instruction

    def get_state(self):
        state = {}
        # get clean url - normalize it by replacing session_id and search query
        full_url = self.env.state['url']
        clean_url = self._normalize_url_query(full_url, self.url_id)
        clean_url = self._canonicalize_known_url_segments(clean_url)
        clean_url = self._augment_confirm_purchase_url(clean_url)
        state['url'] = clean_url

        # get the html
        full_html = self.env.state['html']
        display_text = extract_visible_text(full_html)
        state['html'] = display_text

        # TODO: whether to put available actions to the state
        
        return state

    def _safe_parse_mapping(self, raw_text):
        """Parse option payloads that may be JSON, Python dict strings, or URL-encoded."""
        if raw_text is None:
            return None

        decoded = urllib.parse.unquote(str(raw_text))
        for candidate in (decoded, decoded.replace("'", '"')):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return {str(k): str(v) for k, v in parsed.items()}
            except Exception:
                pass

        try:
            parsed = ast.literal_eval(decoded)
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items()}
        except Exception:
            return None

        return None

    def _canonicalize_mapping(self, mapping):
        if not mapping:
            return "{}"
        normalized = {str(k): str(mapping[k]) for k in sorted(mapping)}
        return json.dumps(normalized, ensure_ascii=False, sort_keys=True)

    def _canonicalize_known_url_segments(self, url):
        """
        Canonicalize option-bearing URL segments so equivalent selections map to the same state.
        """
        parts = url.split('/')
        if len(parts) < 4:
            return url

        page_type = parts[3]
        option_segment_idx = None
        if page_type in ("item_page", "item_sub_page") and len(parts) > 8:
            option_segment_idx = len(parts) - 1
        elif page_type == "done" and len(parts) > 6:
            option_segment_idx = 6

        if option_segment_idx is None:
            return url

        mapping = self._safe_parse_mapping(parts[option_segment_idx])
        if mapping is None:
            return url
        parts[option_segment_idx] = self._canonicalize_mapping(mapping)
        return '/'.join(parts)

    def _extract_item_context_from_state(self, state):
        """
        Extract product and selected options from the previous item page state.
        """
        if not state:
            return None, {}
        state_url = state.get("url", "")
        parts = state_url.split('/')
        if len(parts) < 9 or parts[3] != "item_page":
            return None, {}

        product_id = parts[5]
        options = self._safe_parse_mapping(parts[8]) or {}
        return product_id, options

    def _select_option_context(self, options):
        if not options or self.epsilon <= 0.0:
            return {}

        sorted_keys = sorted(options)
        keep_count = int(len(sorted_keys) * self.epsilon + 1e-9)
        keep_count = max(0, min(len(sorted_keys), keep_count))
        selected_keys = sorted_keys[:keep_count]
        return {key: options[key] for key in selected_keys}

    def _augment_confirm_purchase_url(self, url):
        """
        Attach context from the preceding item page to confirm_purchase states.

        epsilon controls how much of the selected option context is retained:
        - 0.0 keeps the current coarse confirm state
        - larger values retain more option context, using a deterministic prefix of sorted keys
        """
        parts = url.split('/')
        if len(parts) < 5 or parts[3] != "confirm_purchase" or self.epsilon <= 0.0:
            return url

        product_id, options = self._extract_item_context_from_state(self.st)
        if product_id is None:
            return url

        option_context = self._select_option_context(options)
        option_context_str = self._canonicalize_mapping(option_context)
        return f"{url}/ctx/{product_id}/{option_context_str}"
    
    def _normalize_url_query(self, url, url_id):
        """
        Normalize URL by replacing session_id and search query with placeholders.
        
        This enables experience matching across different sessions and search queries.
        
        URL patterns:
        - search_results: http://host/search_results/<session_id>/<search_query>/<page_num>
        - item_page: http://host/item_page/<session_id>/<product_id>/<search_query>/<page_num>/<options>
        - confirm_purchase: http://host/confirm_purchase/<session_id>
        - item_sub_page: http://host/item_sub_page/<session_id>/<product_id>/<search_query>/<page_num>/<sub_page>/<options>
        """
        # Step 1: Replace session_id with placeholder
        # Replace /session_id/ or /session_id at the end to avoid replacing digits in product IDs
        normalized_url = re.sub(r'/' + re.escape(url_id) + r'(?=/|$)', '/' + SID_PLACEHOLDER, url)
        
        # Step 2: Replace search query with placeholder
        parts = normalized_url.split('/')
        
        # search_results URL: query at index 5
        # parts: ['http:', '', 'host', 'search_results', '<session_id>', '<search_query>', '<page_num>']
        if len(parts) > 5 and parts[3] == 'search_results':
            parts[5] = QUERY_PLACEHOLDER
        
        # item_page, confirm_purchase, item_sub_page: query at index 6
        # parts: ['http:', '', 'host', '<page_type>', '<session_id>', '<product_id>', '<search_query>', ...]
        elif len(parts) > 6 and parts[3] in ('item_page', 'confirm_purchase', 'item_sub_page'):
            parts[6] = QUERY_PLACEHOLDER
        
        return '/'.join(parts)

    def get_available_actions(self):
        available_actions = self.env.get_available_actions()
        return available_actions

    def get_action_path(self):
        return self.action_path.copy()

    def get_experience(self):
        if self.st is None or self.prev_action is None or self.st1 is None:
            raise ValueError("[webshop_adaptor] In get_experience(), the history is not set, one of st0, a or st1 is None")
        experience = {
            "id": f"{get_timestamp_ms()}_{self.url_id}_{'-'.join(self.action_path)}",
            "reproduce_method": self.reproduce_method,
            "action_path": self.get_action_path(),  # Use copy() to avoid reference issue
            "st": self.st,
            "action": self.prev_action,
            "st1": self.st1,
        }
        return experience

    # Setters
    def _set_instruction(self):
        """获取环境的 instruction，提取 "Instruction: " 之后的内容"""
        instruction_text = self.env.get_instruction_text()
        return instruction_text.split("Instruction: ", 1)[1].strip()

    # Consultants    
    def is_valid_action(self, action):
        action_status = self.get_available_actions()
        action = action.strip()
        # pattern: must start with "search[" or "click["
        # Examples: search[winter jacket], click[search], click[buy now]
        pattern = r"^(search|click)\[[^\[\]]+?\]$"
        if not bool(re.match(pattern, action)):
            return False
        action = action[:-1].split("[")
        action_type = action[0]
        action_content = action[1]
        if action_type == "search":
            if action_status["has_search_bar"]:
                return True
            return False
        elif action_type == "click":
            if action_content in action_status["clickables"]:
                return True
            return False
        raise ValueError(f"Unrecognized action: {action}")

    def is_finished_state(self, state):
        action_status = self.get_available_actions()
        if not action_status["has_search_bar"] and len(action_status["clickables"]) == 0:
            return True
        return False
    
    # Modifiers
    def initialize_env(self):
        if self.session is not None:
            self.env.reset(session=self.session)
        else:
            self.env.reset()
        self.url_id = self.env.state['url'].split('/')[-1]
        self.instruction = self._set_instruction()
        # set new history
        self.st = None
        self.prev_action = None
        self.st1 = self.get_state()
        self.action_path = []

    def step(self, action):
        # record history
        self.st = self.st1
        self.prev_action = action
        self.action_path.append(action)
        # make history
        self.env.step(action)
        # observe history
        self.st1 = self.get_state()

    def format_action(self, action):
        """
        规范化模型输出；若缺少右括号（常见错误：`click[red`），自动补齐以避免因格式问题卡死。
        """
        action = action.strip().lower()
        if action and '[' in action and ']' not in action and action.count('[') == 1:
            action = action + ']'
        return action

    def get_action_prompt(self, retrieved_experiences=None):
        """生成用于LLM获取下一个action的prompt"""
        if retrieved_experiences is None:
            retrieved_experiences = []
        user_prompt = build_webshop_user_prompt(
            state=self.get_state(),
            instruction=self.get_instruction(),
            action_status=self.get_available_actions(),
            action_path=self.get_action_path(),
            retrieved_experiences=retrieved_experiences,
        )
        prompt = self.format_full_prompt(WEBSHOP_SYSTEM_PROMPT, user_prompt)
        return prompt

    def extract_reward_score(self) -> float:
        html = self.env.state.get("html")
        match = re.search(r'<h3[^>]*id="reward".*?<pre>\s*([0-9.]+)\s*</pre>', html, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Reward score not found in the HTML")
        return float(match.group(1))

    @staticmethod
    def check_finished_and_get_score(state: dict) -> tuple:
        """
        Check if the state is a finished state (done page) and extract the score if so.
        
        Args:
            state: A dict containing 'url' and 'html' keys
            
        Returns:
            A tuple of (is_finished, score):
            - is_finished: True if this is the done/finished page
            - score: The reward score if finished, None otherwise
        """
        url = state.get('url', '')
        
        # Check if this is a finished page by parsing URL structure
        # done URL: http://host/done/<session_id>/<product_id>/<options>
        # parts: ['http:', '', 'host', 'done', '<session_id>', '<product_id>', '<options>']
        parts = url.split('/')
        if len(parts) < 4 or parts[3] != 'done':
            return False, None
        
        # Extract score from HTML
        html = state.get('html', '')
        # Pattern: "Your score (min 0.0, max 1.0) <score>"
        match = re.search(r'Your score \(min 0\.0, max 1\.0\)\s*([0-9.]+)', html)
        if match:
            score = float(match.group(1))
            return True, score
        
        # If URL indicates done but score not found, still return finished but with None score
        raise ValueError(f"Score not found in the HTML")
