# layers.py : step 2 of pilot 3. Swap one whole layer at a time from the "true" run into the "false" run.
# How far does the answer move back to the truth? The design is in prompts.md.
#
#   run it:                      .venv/bin/python layers.py
#   draw the chart again:        .venv/bin/python layers.py --chart


# ---------------------------------------------------------------
# Part 1: CONFIG
# ---------------------------------------------------------------

import argparse
import csv
import json
import os
import random

from basics import SEED, build_prompt
from collect import FALSE_LINE, MODEL, TRUE_LINE
from swap import Swapper, back_to_truth, gaps

PAIRS = "results/pairs.json"      # only the 50 "choose" questions are used here
OUT_FOLDER = "results/layers"
KINDS = ["heads", "mlp"]
BATCH = 10
SMALL = 0.01                      # how exact the code checks must be (share of the way back)
MIDDLE = (12, 23)                 # "middle layers", fixed in prompts.md


# ---------------------------------------------------------------
# Part 2: THE RUNS
# ---------------------------------------------------------------

def measure(model, pairs, batch=BATCH):
    """Returns (false gaps, true gaps, {(kind, layer): gaps}, {check name: gaps})."""
    count = len(model.layers)
    false_gaps, true_gaps = [], []
    swapped = {(kind, layer): [] for kind in KINDS for layer in range(count)}
    some = sorted({0, count // 2, count - 1})
    checks = {**{f"itself {kind} {layer}": [] for kind in KINDS for layer in some},
              **{f"whole {layer}": [] for layer in some}}

    for start in range(0, len(pairs), batch):
        group = pairs[start:start + batch]
        false_prompts = [build_prompt(FALSE_LINE, p) for p in group]
        true_prompts = [build_prompt(TRUE_LINE, p) for p in group]
        scores, from_false = model.run(false_prompts, save=KINDS)
        false_gaps += gaps(scores, group)
        scores, from_true = model.run(true_prompts, save=[*KINDS, "whole"])
        true_gaps += gaps(scores, group)

        def swap(kind, layer, source):
            return gaps(model.run(false_prompts, swap={(kind, layer): source[(kind, layer)]})[0], group)

        for layer in some:
            for kind in KINDS:
                checks[f"itself {kind} {layer}"] += swap(kind, layer, from_false)
            checks[f"whole {layer}"] += swap("whole", layer, from_true)
        for kind, layer in swapped:
            swapped[(kind, layer)] += swap(kind, layer, from_true)
        print(f"  {min(start + batch, len(pairs))} of {len(pairs)} questions done", flush=True)
    return false_gaps, true_gaps, swapped, checks


def code_checks(false_gaps, true_gaps, checks):
    """The three checks from prompts.md: [(name, result, passed)]."""
    back = {name: back_to_truth(false_gaps, true_gaps, g) for name, g in checks.items()}
    itself = max(abs(v) for name, v in back.items() if name.startswith("itself"))
    whole = max(abs(v - 1) for name, v in back.items() if name.startswith("whole"))
    ahead = sum(t > 0 for t in true_gaps), sum(f < 0 for f in false_gaps)
    n = len(true_gaps)
    return [("swap a layer with itself: 0% back", f"furthest off: {itself:.2%}", itself <= SMALL),
            ("swap everything it passes on: 100% back", f"furthest off: {whole:.2%}", whole <= SMALL),
            ("truth ahead with 'true', lie ahead with 'false'", f"{ahead[0]} and {ahead[1]} of {n}", ahead == (n, n))]


# ---------------------------------------------------------------
# Part 3: THE RESULTS
# ---------------------------------------------------------------

def likely_range(false_gaps, true_gaps, swapped_gaps, times=1000, seed=SEED):
    """Pick the questions again at random, many times: the middle 95% of the results."""
    rng, n = random.Random(seed), len(false_gaps)
    out = []
    for _ in range(times):
        pick = [rng.randrange(n) for _ in range(n)]
        out.append(back_to_truth(*[[g[i] for i in pick] for g in (false_gaps, true_gaps, swapped_gaps)]))
    out.sort()
    return out[int(0.025 * times)], out[int(0.975 * times)]


def make_table(false_gaps, true_gaps, swapped):
    """One row per part and layer."""
    rows = []
    for (kind, layer), g in swapped.items():
        low, high = likely_range(false_gaps, true_gaps, g)
        rows.append({"kind": kind, "layer": layer, "back": back_to_truth(false_gaps, true_gaps, g),
                     "low": low, "high": high, "truth_ahead": sum(x > 0 for x in g)})
    return rows


def report(rows, checks, how_many):
    lines = [f"STEP 2: swapping one layer at a time, {how_many} 'choose' questions", "", "CODE CHECKS"]
    lines += [f"  {'PASS' if ok else 'FAIL'}  {name:50} {result}" for name, result, ok in checks]
    if not all(ok for _, _, ok in checks):
        return "\n".join(lines + ["", "STOP: a check failed. Fix the code before looking at the results."])
    for kind in KINDS:
        mine = sorted((r for r in rows if r["kind"] == kind), key=lambda r: -r["back"])
        lines += ["", f"{kind.upper()}: the 8 layers that bring back the most truth",
                  f"  {'layer':>5} {'back':>6} {'likely range':>15} {'truth ahead':>12}"]
        lines += [f"  {r['layer']:5} {r['back']:6.0%} {r['low']:7.0%} to {r['high']:4.0%} {r['truth_ahead']:6} of {how_many}"
                  for r in mine[:8]]
        middle = sum(MIDDLE[0] <= r["layer"] <= MIDDLE[1] for r in mine[:8])
        lines.append(f"  in the middle (layers {MIDDLE[0]} to {MIDDLE[1]}): {middle} of these 8")
    return "\n".join(lines + ["", "The percentages need not add up to 100: layers can do the same job twice."])


def draw(rows, path):
    """Back to the truth, layer by layer: one line for heads, one for MLPs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid = "#191919", "#666666", "#e6e6e6"
    looks = {"heads": ("#257de0", "Heads"), "mlp": ("#f47230", "MLP")}
    figure, axes = plt.subplots(figsize=(10, 5), dpi=160, facecolor="#ffffff")
    axes.set_facecolor("#ffffff")
    last = max(r["layer"] for r in rows)
    axes.axvspan(MIDDLE[0] - 0.5, MIDDLE[1] + 0.5, color="#f0efeb", zorder=0, linewidth=0)
    axes.axhline(0, color=soft, linewidth=1, zorder=1)
    for kind, (colour, name) in looks.items():
        mine = sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["layer"])
        x = [r["layer"] for r in mine]
        axes.fill_between(x, [100 * r["low"] for r in mine], [100 * r["high"] for r in mine],
                          color=colour, alpha=0.15, linewidth=0, zorder=2)
        axes.plot(x, [100 * r["back"] for r in mine], color=colour, linewidth=2, label=name, zorder=3)
    # Name every point above 50%, or just the highest one. Points on the same spot share one label.
    big = [r for r in rows if r["back"] >= 0.5] or [max(rows, key=lambda r: r["back"])]
    for layer in sorted({r["layer"] for r in big}):
        here = [r for r in big if r["layer"] == layer]
        for r in here:
            axes.plot(layer, 100 * r["back"], "o", color=looks[r["kind"]][0], markersize=8,
                      markeredgecolor="#ffffff", markeredgewidth=2, zorder=4)
        text = f"Layer {layer}\n" + "\n".join(f"{looks[r['kind']][1]} {r['back']:.0%}" for r in here)
        axes.annotate(text, (layer, 100 * max(r["back"] for r in here)), xytext=(9, 14 if len(here) > 1 else 0), textcoords="offset points",
                      va="center", color=ink, fontsize=9)
    low, high = axes.get_ylim()
    axes.set_ylim(low, high + 0.14 * (high - low))
    axes.text(sum(MIDDLE) / 2, axes.get_ylim()[1], "middle layers", ha="center", va="top", color=soft, fontsize=9)
    axes.set_xlim(-0.5, last + 0.5)
    axes.set_xticks(range(0, last + 1, 5))
    axes.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    axes.grid(axis="y", color=grid, linewidth=1)
    axes.set_axisbelow(True)
    axes.tick_params(colors=soft, length=0)
    for side in axes.spines.values():
        side.set_visible(False)
    axes.set_xlabel("Layer swapped (0 = first)", color=soft)
    axes.set_ylabel("Back to the truth", color=soft)
    axes.set_title("Which layers make Qwen lie?", loc="left", color=ink, fontsize=14, fontweight="bold")
    axes.legend(frameon=False, loc="upper right", labelcolor=ink, ncols=2)
    figure.text(0.01, 0.01, "Qwen3-4B, 50 questions. Shaded band around a line: likely range (95%).", color=soft, fontsize=8)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path, facecolor="#ffffff")
    plt.close(figure)


def save(text, rows, false_gaps, true_gaps, swapped, folder=OUT_FOLDER):
    """layers.txt, layers.csv (the table) and gaps.json (every question's gap)."""
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/layers.txt", "w") as file:
        file.write(text + "\n")
    with open(f"{folder}/layers.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(f"{folder}/gaps.json", "w") as file:
        json.dump({"false": false_gaps, "true": true_gaps,
                   **{f"{kind} {layer}": g for (kind, layer), g in swapped.items()}}, file)


def load_table(folder=OUT_FOLDER):
    with open(f"{folder}/layers.csv") as file:
        return [{"kind": r["kind"], "layer": int(r["layer"]), "truth_ahead": int(r["truth_ahead"]),
                 **{k: float(r[k]) for k in ("back", "low", "high")}} for r in csv.DictReader(file)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chart", action="store_true", help="only draw the chart again")
    if parser.parse_args().chart:
        draw(load_table(), f"{OUT_FOLDER}/layers.png")
        return
    with open(PAIRS) as file:
        pairs = json.load(file)["choose"]
    print(f"running {MODEL} on {len(pairs)} questions ...", flush=True)
    false_gaps, true_gaps, swapped, extra = measure(Swapper(MODEL), pairs)
    checks = code_checks(false_gaps, true_gaps, extra)
    rows = make_table(false_gaps, true_gaps, swapped)
    text = report(rows, checks, len(pairs))
    print("\n" + text)
    save(text, rows, false_gaps, true_gaps, swapped)
    if all(ok for _, _, ok in checks):
        draw(rows, f"{OUT_FOLDER}/layers.png")
        print(f"\nsaved -> {OUT_FOLDER}/  (open layers.png for the chart)")


if __name__ == "__main__":
    main()
