"""Print the results table (markdown) from results/<model>.jsonl. Mock runs are skipped.

    python scripts/results_table.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def avg(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(x, nd=0):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    runs = {}
    for f in sorted((ROOT / "results").glob("*.jsonl")):
        if not f.stem.endswith("-mock"):
            runs[f.stem] = [json.loads(l) for l in f.open() if l.strip()]

    print("| Model | Success | Avg tool calls | Avg time (s) | Avg tokens in / out | Self-report right |")
    print("|---|---|---|---|---|---|")
    for m, rows in runs.items():
        ok = sum(r["success"] for r in rows)
        reported = [r for r in rows if r["reported_success"] is not None]
        right = sum(r["reported_success"] == r["success"] for r in reported)
        print(f"| {m} | {ok}/{len(rows)} | {fmt(avg(r['tool_calls'] for r in rows), 1)} "
              f"| {fmt(avg(r['seconds'] for r in rows))} "
              f"| {fmt(avg(r['input_tokens'] for r in rows))} / {fmt(avg(r['output_tokens'] for r in rows))} "
              f"| {right}/{len(reported)} |")

    models = list(runs)
    print("\n| Trial | Sponge at (x, y) | " + " | ".join(models) + " |")
    print("|---|---|" + "---|" * len(models))
    for i in range(max(len(r) for r in runs.values())):
        pos = next((tuple(r[i]["cube_pos"]) for r in runs.values() if i < len(r)), None)
        cells = []
        for m in models:
            r = runs[m][i] if i < len(runs[m]) else None
            if r is None:
                cells.append("-")
                continue
            calls = r["tool_calls"] if r["tool_calls"] is not None else "?"
            mark = "success" if r["success"] else ("fail, out of steps" if calls == 25 else "fail")
            cells.append(f"{mark} ({calls} calls)")
        print(f"| {i + 1} | {pos} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
