"""Warden: information-flow control for LLM agents.

Prompt injection works because an agent mixes the user's instructions and
attacker-controlled data in one context. Warden enforces the separation in code:
untrusted data is labelled, hidden from the planning model behind handles,
tracked through every tool call, and checked against a declarative policy before
anything with side effects runs.
"""

__version__ = "0.1.0"
