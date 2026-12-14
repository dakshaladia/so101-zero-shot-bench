"""One adapter per provider. Each runs the same loop:
send prompt -> model calls tools -> we run them on the robot -> send results back
-> repeat until task_complete or max_steps.
"""

from dataclasses import dataclass, field

SYSTEM_PROMPT = """You control a 6-DoF SO-101 robot arm with a parallel gripper. A camera on the arm photographs the table
from above, always from the same fixed viewpoint (get_image moves the arm there first).

Coordinates: point in the camera image with x, y from 0 to 1000 (x: left->right, y: top->bottom).
Heights are in cm above the table. The cylinder is about 4 cm wide and 5 cm tall; the open gripper is about 6 cm wide.

Work step by step. Look before you act, and look again to check your work.
When you are finished, call task_complete exactly once."""

TASK = "Pick up the small silver cylinder and put it in the silver bowl."


@dataclass
class AgentResult:
    model: str
    reported_success: bool | None = None
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    error: str | None = None
    transcript: list = field(default_factory=list)


def make_agent(model_cfg: dict):
    p = model_cfg["provider"]
    if p == "anthropic":
        from .claude import ClaudeAgent
        return ClaudeAgent(model_cfg)
    if p == "openai":  # Responses API: OpenAI reasoning models only take tools there
        from .openai_responses import OpenAIResponsesAgent
        return OpenAIResponsesAgent(model_cfg)
    if p == "openai_compatible":
        from .openai_chat import OpenAIChatAgent
        return OpenAIChatAgent(model_cfg)
    if p == "gemini":
        from .gemini import GeminiAgent
        return GeminiAgent(model_cfg)
    raise ValueError(f"unknown provider {p}")
