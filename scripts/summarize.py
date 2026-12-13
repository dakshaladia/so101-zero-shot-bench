"""Print one results table across all models from results/*.jsonl."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.config import ROOT  # noqa: E402

rows = []
for p in sorted((ROOT / "results").glob("*.jsonl")):
    trials = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if not trials:
        continue
    n = len(trials)
    ok = sum(t["success"] for t in trials)
    avg = lambda k: sum(t[k] for t in trials) / n
    rows.append((p.stem, f"{ok}/{n}", f"{avg('tool_calls'):.1f}", f"{avg('seconds'):.0f}",
                 f"{avg('input_tokens'):.0f}", f"{avg('output_tokens'):.0f}"))

head = ("model", "success", "tool calls", "sec/trial", "in tok", "out tok")
print("| " + " | ".join(head) + " |")
print("|" + "---|" * len(head))
for r in rows:
    print("| " + " | ".join(r) + " |")
