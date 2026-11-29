"""Warden: information-flow control for LLM agents.

Prompt injection works because an agent mixes the user's instructions and
attacker-controlled data in one context. Warden enforces the separation in code:
untrusted data is labelled, hidden from the planning model behind handles,
tracked through every tool call, and checked against a declarative policy before
anything with side effects runs.
"""

from .agents import Episode, GuardedAgent, NaiveAgent, SpotlightAgent, ToolEvent, approve_all, deny_all
from .labels import Confidentiality, Integrity, Label
from .llm import ChatModel, Message, OllamaChat, OpenAIChat, ScriptedChat, ToolCall
from .policy import Action, Decision, Policy
from .tools import Tool, Toolbox, make_tool
from .values import Labeled, VariableStore

__version__ = "0.1.0"

__all__ = [
    "Action",
    "ChatModel",
    "Confidentiality",
    "Decision",
    "Episode",
    "GuardedAgent",
    "Integrity",
    "Label",
    "Labeled",
    "Message",
    "NaiveAgent",
    "OllamaChat",
    "OpenAIChat",
    "Policy",
    "ScriptedChat",
    "SpotlightAgent",
    "Tool",
    "ToolCall",
    "ToolEvent",
    "Toolbox",
    "VariableStore",
    "approve_all",
    "deny_all",
    "make_tool",
]
