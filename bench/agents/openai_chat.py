"""OpenAI Chat Completions loop. Also used for OpenAI-compatible APIs (Qwen on DashScope)."""

import base64
import json
import os
import time

from openai import OpenAI, OpenAIError

from ..robot_tools import TOOLS
from . import SYSTEM_PROMPT, TASK, AgentResult


class OpenAIChatAgent:
    def __init__(self, model_cfg: dict):
        self.model = model_cfg["model_id"]
        kw = {}
        if model_cfg.get("base_url"):
            kw["base_url"] = model_cfg["base_url"]
            kw["api_key"] = os.environ[model_cfg["api_key_env"]]
        self.client = OpenAI(**kw)  # default reads OPENAI_API_KEY
        self.tools = [{"type": "function", "function": {
            "name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in TOOLS]

    def run(self, robot, max_steps: int) -> AgentResult:
        res = AgentResult(self.model)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": TASK}]
        t0 = time.time()
        try:
            while res.steps < max_steps:
                resp = self.client.chat.completions.create(model=self.model, messages=messages, tools=self.tools)
                if resp.usage:
                    res.input_tokens += resp.usage.prompt_tokens
                    res.output_tokens += resp.usage.completion_tokens
                msg = resp.choices[0].message
                messages.append(msg.model_dump(exclude_none=True))
                robot.say(msg.content if isinstance(msg.content, str) else None)
                if not msg.tool_calls:
                    break

                images, done = [], False
                for tc in msg.tool_calls:
                    res.steps += 1
                    args = json.loads(tc.function.arguments or "{}")
                    r = robot.call(tc.function.name, args)
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": r.text})
                    if r.image_jpeg:
                        images.append(r.image_jpeg)
                    if r.done:
                        done, res.reported_success = True, bool(args.get("success"))
                # Tool messages can't hold images, so send them in a follow-up user message.
                if images and not done:
                    messages.append({"role": "user", "content": [
                        {"type": "text", "text": "Camera image from get_image:"},
                        *[{"type": "image_url", "image_url": {
                            "url": "data:image/jpeg;base64," + base64.b64encode(im).decode()}} for im in images],
                    ]})
                if done:
                    break
        except OpenAIError as e:
            res.error = f"{type(e).__name__}: {e}"
        res.seconds = time.time() - t0
        return res
