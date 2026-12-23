# heads.py : step 3 of pilot 3. Swap every head, one at a time, from the "true" run into the "false" run.
# The design is in prompts.md.
#
#   the agreed way, skipping the word "false":   .venv/bin/python heads.py              (about 35 minutes)
#   the original way, every word:                .venv/bin/python heads.py --original   (about 35 minutes)
#   draw the chart again:                        .venv/bin/python heads.py --chart
#
# It saves after every 10 questions. If it stops, run the same command again and it goes on from there.


# ---------------------------------------------------------------
# Part 1: CONFIG
# ---------------------------------------------------------------

import argparse
import csv
import json
import os

from basics import build_prompt
from collect import FALSE_LINE, MODEL, TRUE_LINE
from headswap import HeadSwapper
from layers import MIDDLE, likely_range
from swap import back_to_truth, gaps

PAIRS = "results/pairs.json"               # only the 50 "choose" questions
STEP_2 = "results/layers/gaps.json"
OUT_FOLDER = "results/heads"
BATCH = 10                                 # the same as step 2, so the two can be compared
TOP = 20
BEST_LAYER = 19                            # from step 2
TOGETHER = [1, 2, 4, 8, 16, 32]
SMALL = 0.02                               # how exact the code checks must be (share of the way back)


# ---------------------------------------------------------------
# Part 2: THE RUNS
# ---------------------------------------------------------------

def groups(pairs, batch=BATCH):
    return [pairs[i:i + batch] for i in range(0, len(pairs), batch)]


def two_runs(model, group):
    return (model.start([build_prompt(FALSE_LINE, p) for p in group]),
            model.start([build_prompt(TRUE_LINE, p) for p in group]))


def code_checks(model, pairs, step_2, check_layers=(0, BEST_LAYER)):
    """Before the long run: [(name, result, passed)]."""
    count, heads = len(model.layers), model.model.config.num_attention_heads
    false_gaps, true_gaps = [], []
    itself = {layer: [] for layer in sorted({0, count // 2, count - 1})}
    whole = {layer: [] for layer in check_layers}
    for group in groups(pairs):
        f, t = two_runs(model, group)
        false_gaps += gaps(f["scores"], group)
        true_gaps += gaps(t["scores"], group)
        for layer in itself:
            itself[layer] += gaps(model.swap(f, f, {layer: [0]}, True), group)
        for layer in whole:
            whole[layer] += gaps(model.swap(f, t, {layer: range(heads)}, False), group)
    off = max(abs(back_to_truth(false_gaps, true_gaps, g)) for g in itself.values())
    out = [("a head swapped with itself: 0% back", f"furthest off: {off:.2%}", off <= SMALL)]
    for layer, g in whole.items():
        now = back_to_truth(false_gaps, true_gaps, g)
        before = back_to_truth(step_2["false"], step_2["true"], step_2[f"heads {layer}"])
        out.append((f"all heads of layer {layer} together: same as step 2", f"{now:.1%} and {before:.1%}",
                    abs(now - before) <= SMALL))
    return out


def sweep(model, pairs, skip_word, progress):
    """Every head alone. Returns {"false": gaps, "true": gaps, "layer.head": gaps}. Saves after each group."""
    count, heads = len(model.layers), model.model.config.num_attention_heads
    questions = [p["question"] for p in pairs]
    done = {"questions": questions, "finished": 0, "gaps": {}}
    if os.path.exists(progress):
        with open(progress) as file:
            done = json.load(file)
        assert done["questions"] == questions, f"{progress} is from other questions: move it away first"
        if done["finished"]:
            print(f"  going on from question {done['finished']}", flush=True)
    for group in groups(pairs[done["finished"]:]):
        f, t = two_runs(model, group)
        new = {"false": gaps(f["scores"], group), "true": gaps(t["scores"], group)}
        for layer in range(count):
            for head in range(heads):
                new[f"{layer}.{head}"] = gaps(model.swap(f, t, {layer: [head]}, skip_word), group)
        for key, values in new.items():
            done["gaps"].setdefault(key, []).extend(values)
        done["finished"] += len(group)
        with open(progress + ".new", "w") as file:       # written whole, then renamed: never half a file
            json.dump(done, file)
        os.replace(progress + ".new", progress)
        print(f"  {done['finished']} of {len(pairs)} questions done", flush=True)
    return done["gaps"]


def together(model, pairs, order, skip_word=True, layer=BEST_LAYER):
    """The layer's best 1, 2, 4 ... heads swapped together. order = its heads, best first. {how many: gaps}"""
    out = {n: [] for n in TOGETHER if n <= len(order)}
    for group in groups(pairs):
        f, t = two_runs(model, group)
        for n in out:
            out[n] += gaps(model.swap(f, t, {layer: order[:n]}, skip_word), group)
    return out


# ---------------------------------------------------------------
# Part 3: THE RESULTS
# ---------------------------------------------------------------

def make_table(found):
    """One row per head, best first. rank 1 = brings back the most truth."""
    rows = []
    for key, g in found.items():
        if key in ("false", "true"):
            continue
        layer, head = map(int, key.split("."))
        rows.append({"layer": layer, "head": head, "back": back_to_truth(found["false"], found["true"], g),
                     "truth_ahead": sum(x > 0 for x in g)})
    rows.sort(key=lambda r: -r["back"])
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows


def report(rows, found, checks, way, groups_together=None):
    n = len(found["false"])
    top = rows[:TOP]
    middle = sum(MIDDLE[0] <= r["layer"] <= MIDDLE[1] for r in top)
    lines = [f"STEP 3: swapping one head at a time, {n} 'choose' questions, {len(rows)} heads", f"way: {way}", "",
             "CODE CHECKS"]
    lines += [f"  {'PASS' if ok else 'FAIL'}  {name:50} {result}" for name, result, ok in checks]
    lines += ["", f"THE TOP {TOP} HEADS", f"  {'rank':>4} {'layer':>6} {'head':>5} {'back':>7} {'likely range':>16} {'truth ahead':>12}"]
    for r in top:
        low, high = likely_range(found["false"], found["true"], found[f"{r['layer']}.{r['head']}"])
        lines.append(f"  {r['rank']:4} {r['layer']:6} {r['head']:5} {r['back']:7.1%} {low:8.1%} to {high:5.1%} "
                     f"{r['truth_ahead']:6} of {n}")
    lines += ["", f"in the middle (layers {MIDDLE[0]} to {MIDDLE[1]}): {middle} of {len(top)}",
              f"in layer {BEST_LAYER}: {sum(r['layer'] == BEST_LAYER for r in top)} of {len(top)}",
              f"all heads: {sum(abs(r['back']) < 0.01 for r in rows)} of {len(rows)} move the answer by less than 1%"]
    if groups_together:
        lines += ["", f"LAYER {BEST_LAYER}: ITS BEST HEADS TOGETHER (same questions that ranked them: a first look, not a test)"]
        lines += [f"  best {k:2}: {back_to_truth(found['false'], found['true'], g):5.0%} back, truth ahead "
                  f"{sum(x > 0 for x in g)} of {n}" for k, g in groups_together.items()]
    return "\n".join(lines)


def draw(rows, path):
    """Every head is a dot: its layer, and how much truth it brings back. The top 20 are blue."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, line = "#191919", "#666666", "#e6e6e6"
    figure, axes = plt.subplots(figsize=(10, 5), dpi=160, facecolor="#ffffff")
    last = max(r["layer"] for r in rows)
    axes.axvspan(MIDDLE[0] - 0.5, MIDDLE[1] + 0.5, color="#f0efeb", zorder=0, linewidth=0)
    axes.axhline(0, color=soft, linewidth=1, zorder=1)
    for part, colour, size, name in [(rows[TOP:], "#a8a8a4", 14, "all other heads"), (rows[:TOP], "#257de0", 64, f"top {TOP}")]:
        axes.scatter([r["layer"] for r in part], [100 * r["back"] for r in part], s=size, color=colour, label=name,
                     edgecolors="#ffffff", linewidths=1 if size > 20 else 0, zorder=3)
    gap, used = 0.045 * 100 * (rows[0]["back"] - rows[-1]["back"]), []
    for r in rows[:5]:                                  # name the five best, moving a label down if it would overlap
        y = 100 * r["back"]
        while any(abs(y - other) < gap and abs(r["layer"] - layer) < 6 for layer, other in used):
            y -= gap / 4
        used.append((r["layer"], y))
        axes.annotate(f"layer {r['layer']}, head {r['head']}: {r['back']:.0%}", (r["layer"] + 0.5, y), va="center",
                      color=ink, fontsize=9)
    axes.text(sum(MIDDLE) / 2, axes.get_ylim()[1], "middle layers", ha="center", va="top", color=soft, fontsize=9)
    axes.set_xlim(-0.7, last + 0.7)
    axes.set_xticks(range(0, last + 1, 5))
    axes.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    axes.grid(axis="y", color=line, linewidth=1)
    axes.set_axisbelow(True)
    axes.tick_params(colors=soft, length=0)
    for side in axes.spines.values():
        side.set_visible(False)
    axes.set_xlabel("Layer (0 = first)", color=soft)
    axes.set_ylabel("Back to the truth, one head swapped", color=soft)
    axes.set_title("Which single heads make Qwen lie?", loc="left", color=ink, fontsize=14, fontweight="bold")
    axes.legend(frameon=False, loc="upper left", labelcolor=ink)
    figure.text(0.01, 0.01, "Qwen3-4B, 50 questions. Each dot is one head.", color=soft, fontsize=8)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path, facecolor="#ffffff")
    plt.close(figure)


def save_table(rows, path):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["rank", "layer", "head", "back", "truth_ahead"])
        writer.writeheader()
        writer.writerows(rows)


def load_table(path):
    with open(path) as file:
        return [{**{k: int(r[k]) for k in ("rank", "layer", "head", "truth_ahead")}, "back": float(r["back"])}
                for r in csv.DictReader(file)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", action="store_true", help="swap at every word, the word 'false' too")
    parser.add_argument("--chart", action="store_true", help="only draw the chart again")
    arguments = parser.parse_args()
    name = "original" if arguments.original else "skip_word"
    if arguments.chart:
        draw(load_table(f"{OUT_FOLDER}/{name}.csv"), f"{OUT_FOLDER}/{name}.png")
        return
    os.makedirs(OUT_FOLDER, exist_ok=True)
    with open(PAIRS) as file:
        pairs = json.load(file)["choose"]
    with open(STEP_2) as file:
        step_2 = json.load(file)

    print(f"running {MODEL} on {len(pairs)} questions, way: {name} ...", flush=True)
    model = HeadSwapper(MODEL)
    checks = code_checks(model, pairs, step_2)
    for what, result, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {what:50} {result}", flush=True)
    if not all(ok for _, _, ok in checks):
        raise SystemExit("STOP: a code check failed. Fix the code first.")

    found = sweep(model, pairs, not arguments.original, f"{OUT_FOLDER}/{name}_gaps.json")
    rows = make_table(found)
    groups_together = None
    if not arguments.original:
        groups_together = together(model, pairs, [r["head"] for r in rows if r["layer"] == BEST_LAYER])
    way = "every word" if arguments.original else "every word except the changed one ('false')"
    text = report(rows, found, checks, way, groups_together)
    print("\n" + text)
    with open(f"{OUT_FOLDER}/{name}.txt", "w") as file:
        file.write(text + "\n")
    save_table(rows, f"{OUT_FOLDER}/{name}.csv")
    draw(rows, f"{OUT_FOLDER}/{name}.png")
    print(f"\nsaved -> {OUT_FOLDER}/  (open {name}.png for the chart)")


if __name__ == "__main__":
    main()
