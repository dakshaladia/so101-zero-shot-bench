import base64
import time

import anthropic

from ..robot_tools import TOOLS
from . import SYSTEM_PROMPT, TASK, AgentResult


class ClaudeAgent:
    def __init__(self, model_cfg: dict):
        self.model = model_cfg["model_id"]
        self.client = anthropic.Anthropic()  # ANTHROPIC_API_KEY or `ant auth login`
        self.tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["parameters"], "strict": True}
            for t in TOOLS
        ]

    def run(self, robot, max_steps: int) -> AgentResult:
        res = AgentResult(self.model)
        messages = [{"role": "user", "content": TASK}]
        t0 = time.time()
        try:
            while res.steps < max_steps:
                resp = self.client.messages.create(
                    model=self.model,
                    max_tokens=16000,
                    system=SYSTEM_PROMPT,
                    tools=self.tools,
                    output_config={"effort": "medium"},
                    thinking={"type": "adaptive", "display": "summarized"},  # readable reasoning summary for the log
                    messages=messages,
                )
                res.input_tokens += resp.usage.input_tokens
                res.output_tokens += resp.usage.output_tokens
                messages.append({"role": "assistant", "content": resp.content})
                if resp.stop_reason != "tool_use":
                    robot.say(" ".join(b.text for b in resp.content if b.type == "text"))
                    res.error = None if resp.stop_reason == "end_turn" else f"stop_reason={resp.stop_reason}"
                    break

                robot.say(" ".join(b.thinking for b in resp.content if b.type == "thinking" and b.thinking), "model_thinks")
                robot.say(" ".join(b.text for b in resp.content if b.type == "text"))
                results, done = [], False
                for b in resp.content:
                    if b.type != "tool_use":
                        continue
                    res.steps += 1
                    r = robot.call(b.name, b.input)
                    content = [{"type": "text", "text": r.text}]
                    if r.image_jpeg:
                        content.append({"type": "image", "source": {
                            "type": "base64", "media_type": "image/jpeg",
                            "data": base64.standard_b64encode(r.image_jpeg).decode()}})
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": content})
                    if r.done:
                        done, res.reported_success = True, bool(b.input.get("success"))
                messages.append({"role": "user", "content": results})
                if done:
                    break
        except anthropic.APIError as e:
            res.error = f"{type(e).__name__}: {e}"
        res.seconds = time.time() - t0
        return res
