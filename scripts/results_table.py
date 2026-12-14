"""Print the results table (markdown) from results/<model>.jsonl. Mock runs are skipped.

    python3 scripts/results_table.py                     # results/ (the current version's runs)
    python3 scripts/results_table.py results/v1/sponge   # a frozen version

Cost = tokens x the `price` in config.yaml. Trials with no token counts (stopped by hand) are left out.
"""

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def avg(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(x, nd=0):
    return "-" if x is None else f"{x:.{nd}f}"


def cost(r, price):
    """USD for one trial from its token counts; None if unknown."""
    if not price or r["input_tokens"] is None:
        return None
    return (r["input_tokens"] * price[0] + r["output_tokens"] * price[1]) / 1e6


def main():
    prices = {m: c.get("price") for m, c in yaml.safe_load((ROOT / "config.yaml").open())["models"].items()}
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    runs = {}
    for f in sorted(folder.glob("*.jsonl")):
        if not f.stem.endswith("-mock") and f.stem in prices:
            runs[f.stem] = [json.loads(l) for l in f.open() if l.strip()]
    if not runs:
        print(f"No model results in {folder}")
        return

    print("| Model | Success | Avg tool calls | Avg time (s) | Avg tokens in / out | Avg cost / trial | Total cost | Self-report right |")
    print("|---|---|---|---|---|---|---|---|")
    for m, rows in runs.items():
        ok = sum(r["success"] for r in rows)
        reported = [r for r in rows if r["reported_success"] is not None]
        right = sum(r["reported_success"] == r["success"] for r in reported)
        print(f"| {m} | {ok}/{len(rows)} | {fmt(avg(r['tool_calls'] for r in rows), 1)} "
              f"| {fmt(avg(r['seconds'] for r in rows))} "
              f"| {fmt(avg(r['input_tokens'] for r in rows))} / {fmt(avg(r['output_tokens'] for r in rows))} "
              f"| ${fmt(avg(cost(r, prices.get(m)) for r in rows), 3)} "
              f"| ${sum(c for r in rows if (c := cost(r, prices.get(m))) is not None):.2f} "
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
            c = cost(r, prices.get(m))
            cells.append(f"{mark} ({calls} calls{', $' + format(c, '.3f') if c is not None else ''})")
        print(f"| {i + 1} | {pos} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
