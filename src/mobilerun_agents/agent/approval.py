from mobilerun.core.operator.approval import IndexedTapApproval as TapGrant

from mobilerun_agents.agent.action_selector import ActionSelector
from mobilerun_agents.agent.action_selector.decision_model.base import DecisionSelector
from mobilerun_agents.agent.action_selector.delegating import DelegatingSelector
from mobilerun_agents.agent.action_selector.llm.base import LLMSelector
from mobilerun_agents.config.user_config import ToolsConfig


class IndexedTapApproval(TapGrant):
    @staticmethod
    def offers_indexed_taps(selector: ActionSelector, tools: ToolsConfig) -> bool:
        """Report whether the selector is configured to offer indexed taps."""
        if "tap_element" in (tools.exclude or ()):
            return False
        if isinstance(selector, DelegatingSelector):
            return IndexedTapApproval.offers_indexed_taps(
                selector.primary, tools
            ) or IndexedTapApproval.offers_indexed_taps(selector.delegate, tools)
        if isinstance(selector, DecisionSelector) and "tap_element" in selector.exclude:
            return False
        return isinstance(selector, (DecisionSelector, LLMSelector)) and selector.vision != "only"
