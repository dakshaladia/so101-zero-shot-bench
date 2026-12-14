"""OpenAI Responses API loop. Newer OpenAI reasoning models only allow tools here, not in Chat Completions."""

import base64
import json
import time

from openai import OpenAI, OpenAIError

from ..robot_tools import TOOLS
from . import SYSTEM_PROMPT, TASK, AgentResult


class OpenAIResponsesAgent:
    def __init__(self, model_cfg: dict):
        self.model = model_cfg["model_id"]
        self.effort = model_cfg.get("reasoning_effort")  # None = the model's default
        self.client = OpenAI()  # reads OPENAI_API_KEY
        self.tools = [{"type": "function", "name": t["name"], "description": t["description"],
                       "parameters": t["parameters"]} for t in TOOLS]

    def run(self, robot, max_steps: int) -> AgentResult:
        res = AgentResult(self.model)
        inp, prev = [{"role": "user", "content": TASK}], None
        t0 = time.time()
        try:
            while res.steps < max_steps:
                kw = {"model": self.model, "instructions": SYSTEM_PROMPT, "input": inp, "tools": self.tools}
                if prev:  # the server keeps the conversation, including the model's reasoning
                    kw["previous_response_id"] = prev
                kw["reasoning"] = {"summary": "auto"}  # readable reasoning summary for the log
                if self.effort:
                    kw["reasoning"]["effort"] = self.effort
                resp = self.client.responses.create(**kw)
                prev = resp.id
                if resp.usage:
                    res.input_tokens += resp.usage.input_tokens
                    res.output_tokens += resp.usage.output_tokens
                robot.say(" ".join(s.text for o in resp.output if o.type == "reasoning"
                                   for s in (o.summary or [])), "model_thinks")
                robot.say(resp.output_text)
                calls = [o for o in resp.output if o.type == "function_call"]
                if not calls:
                    break

                inp, images, done = [], [], False
                for c in calls:
                    res.steps += 1
                    args = json.loads(c.arguments or "{}")
                    r = robot.call(c.name, args)
                    inp.append({"type": "function_call_output", "call_id": c.call_id, "output": r.text})
                    if r.image_jpeg:
                        images.append(r.image_jpeg)
                    if r.done:
                        done, res.reported_success = True, bool(args.get("success"))
                if done:
                    break
                if images:  # photos go in a user message right after the tool results
                    inp.append({"role": "user", "content": [
                        {"type": "input_text", "text": "Camera image from get_image:"},
                        *[{"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(im).decode()}
                          for im in images],
                    ]})
        except OpenAIError as e:
            res.error = f"{type(e).__name__}: {e}"
        res.seconds = time.time() - t0
        return res
