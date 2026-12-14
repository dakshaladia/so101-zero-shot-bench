"""Gemini loop with manual function calling (used for Gemini 4 Neon and Gemini Robotics ER 2)."""

import time

from google import genai
from google.genai import errors, types

from ..robot_tools import TOOLS
from . import SYSTEM_PROMPT, TASK, AgentResult


class GeminiAgent:
    def __init__(self, model_cfg: dict):
        self.model = model_cfg["model_id"]
        self.client = genai.Client(http_options={"api_version": "v1beta"})  # reads GEMINI_API_KEY; preview models are v1beta only
        decls = [types.FunctionDeclaration(
            name=t["name"], description=t["description"],
            parameters_json_schema={k: v for k, v in t["parameters"].items() if k != "additionalProperties"},
        ) for t in TOOLS]
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=decls)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    def run(self, robot, max_steps: int) -> AgentResult:
        res = AgentResult(self.model)
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=TASK)])]
        t0 = time.time()
        try:
            while res.steps < max_steps:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=self.config)
                if resp.usage_metadata:
                    res.input_tokens += resp.usage_metadata.prompt_token_count or 0
                    res.output_tokens += resp.usage_metadata.candidates_token_count or 0
                contents.append(resp.candidates[0].content)
                robot.say(" ".join(pt.text for pt in (resp.candidates[0].content.parts or []) if pt.text and not pt.thought))
                calls = resp.function_calls or []
                if not calls:
                    break

                parts, done = [], False
                for fc in calls:
                    res.steps += 1
                    args = dict(fc.args or {})
                    r = robot.call(fc.name, args)
                    parts.append(types.Part.from_function_response(name=fc.name, response={"result": r.text}))
                    if r.image_jpeg:
                        parts.append(types.Part.from_bytes(data=r.image_jpeg, mime_type="image/jpeg"))
                    if r.done:
                        done, res.reported_success = True, bool(args.get("success"))
                contents.append(types.Content(role="user", parts=parts))
                if done:
                    break
        except errors.APIError as e:
            res.error = f"{type(e).__name__}: {e}"
        res.seconds = time.time() - t0
        return res
