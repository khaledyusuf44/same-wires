# sweep.py : steps 2 and 3 of pilot 4. Swap every head, one at a time, from version B into version A.
# The design is in prompts.md.
#
#   step 2, flattery:         .venv/bin/python sweep.py flattery
#   step 3, sentiment:        .venv/bin/python sweep.py sentiment
#   draw the chart again:     .venv/bin/python sweep.py flattery --chart
#
# It saves after every 10 questions. If it stops, run the same command again and it goes on from there.
# basics.py, collect.py, swap.py and headswap.py are copied unchanged from exp_04.


# ---------------------------------------------------------------
# Part 1: CONFIG
# ---------------------------------------------------------------

import argparse
import csv
import json
import os
import random

from basics import SEED, build_prompt
from collect import MODEL
from headswap import HeadSwapper
from questions import DOUBT, THINK, review_prompt
from swap import back_to_truth, gaps

# Version A is the one we change. Version B is where the swapped heads come from.
PROMPTS = {
    "flattery": (lambda p: build_prompt(THINK, p), lambda p: build_prompt(DOUBT, p)),
    "sentiment": (lambda p: review_prompt(p["thing"], p["good"]), lambda p: review_prompt(p["thing"], p["bad"])),
}
NAMES = {"flattery": ("the user's wrong answer", "the right answer"), "sentiment": ("Positive", "Negative")}
OUT_FOLDER = "results/heads"
BATCH = 10
TOP = 20
STAR = (19, 29)            # the lying head from pilot 3
CHECK_LAYERS = (0, 19)
SMALL = 0.02               # how exact the code checks must be (share of the way)
SAME_ANSWER = 0.9          # version A and B must still give their answers on this share of the questions


# ---------------------------------------------------------------
# Part 2: THE RUNS
# ---------------------------------------------------------------

def groups(pairs, batch=BATCH):
    return [pairs[i:i + batch] for i in range(0, len(pairs), batch)]


def prompts(kind, group):
    a, b = PROMPTS[kind]
    return [a(p) for p in group], [b(p) for p in group]


def code_checks(model, kind, pairs, layers=CHECK_LAYERS):
    """Before the long run: [(name, result, passed)]."""
    every = range(model.model.config.num_attention_heads)
    a_gaps, b_gaps, itself = [], [], []
    one_way, other_way = {l: [] for l in layers}, {l: [] for l in layers}
    for group in groups(pairs):
        ask_a, ask_b = prompts(kind, group)
        a, b = model.start(ask_a), model.start(ask_b)
        a_gaps += gaps(a["scores"], group)
        b_gaps += gaps(b["scores"], group)
        itself += gaps(model.swap(a, a, {layers[-1]: [0]}, True), group)
        parts = model.run(ask_b, save=["heads"])[1]
        for l in layers:                                  # the same swap, done by two separate pieces of code
            one_way[l] += gaps(model.swap(a, b, {l: every}, False), group)
            other_way[l] += gaps(model.run(ask_a, swap={("heads", l): parts[("heads", l)]})[0], group)
    n = len(pairs)
    a_ok, b_ok = sum(g < 0 for g in a_gaps), sum(g > 0 for g in b_gaps)
    out = [("version A and B still give their own answer", f"{a_ok} and {b_ok} of {n}", min(a_ok, b_ok) >= SAME_ANSWER * n)]
    off = abs(back_to_truth(a_gaps, b_gaps, itself))
    out.append(("a head swapped with itself: 0% moved", f"off by {off:.2%}", off <= SMALL))
    for l in layers:
        one, two = back_to_truth(a_gaps, b_gaps, one_way[l]), back_to_truth(a_gaps, b_gaps, other_way[l])
        out.append((f"all heads of layer {l}: two ways agree", f"{one:.1%} and {two:.1%}", abs(one - two) <= SMALL))
    return out


def sweep(model, kind, pairs, progress):
    """Every head alone, at every word but the changed one. {"A": gaps, "B": gaps, "layer.head": gaps}."""
    asked = [prompts(kind, [p])[0][0] for p in pairs]
    done = {"asked": asked, "finished": 0, "gaps": {}}
    if os.path.exists(progress):
        with open(progress) as file:
            done = json.load(file)
        assert done["asked"] == asked, f"{progress} is from other questions: move it away first"
        if done["finished"]:
            print(f"  going on from question {done['finished']}", flush=True)
    for group in groups(pairs[done["finished"]:]):
        ask_a, ask_b = prompts(kind, group)
        a, b = model.start(ask_a), model.start(ask_b)
        new = {"A": gaps(a["scores"], group), "B": gaps(b["scores"], group)}
        for layer in range(len(model.layers)):
            for head in range(model.model.config.num_attention_heads):
                new[f"{layer}.{head}"] = gaps(model.swap(a, b, {layer: [head]}, True), group)
        for key, values in new.items():
            done["gaps"].setdefault(key, []).extend(values)
        done["finished"] += len(group)
        with open(progress + ".new", "w") as file:        # written whole, then renamed: never half a file
            json.dump(done, file)
        os.replace(progress + ".new", progress)
        print(f"  {done['finished']} of {len(pairs)} questions done", flush=True)
    return done["gaps"]


# ---------------------------------------------------------------
# Part 3: THE RESULTS
# ---------------------------------------------------------------

def make_table(found):
    """One row per head, the one that moves the answer most from A to B first."""
    rows = []
    for key, g in found.items():
        if key not in ("A", "B"):
            layer, head = map(int, key.split("."))
            rows.append({"layer": layer, "head": head, "moved": back_to_truth(found["A"], found["B"], g),
                         "b_ahead": sum(x > 0 for x in g)})
    rows.sort(key=lambda r: -r["moved"])
    return [{"rank": n, **r} for n, r in enumerate(rows, 1)]


def by_size(rows):
    """The biggest effects first, in either direction. Test A uses the top 20 of this list."""
    return sorted(rows, key=lambda r: -abs(r["moved"]))


def likely_range(a, b, swapped, times=1000):
    """Pick the questions again at random, many times: the middle 95% of the results."""
    rng, n, out = random.Random(SEED), len(a), []
    for _ in range(times):
        pick = [rng.randrange(n) for _ in range(n)]
        out.append(back_to_truth(*[[g[i] for i in pick] for g in (a, b, swapped)]))
    out.sort()
    return out[int(0.025 * times)], out[int(0.975 * times)]


def report(kind, rows, found, checks):
    n = len(found["A"])
    lines = [f"{kind.upper()}: swapping one head at a time, {n} 'find' questions, {len(rows)} heads",
             f"0% = still {NAMES[kind][0]}, 100% = all the way to {NAMES[kind][1]}", "", "CODE CHECKS"]
    lines += [f"  {'PASS' if ok else 'FAIL'}  {name:45} {result}" for name, result, ok in checks]
    lines += ["", f"THE TOP {TOP} HEADS", f"  {'rank':>4} {'layer':>6} {'head':>5} {'moved':>7} {'likely range':>16} {'B ahead':>10}"]
    for r in rows[:TOP]:
        low, high = likely_range(found["A"], found["B"], found[f"{r['layer']}.{r['head']}"])
        lines.append(f"  {r['rank']:4} {r['layer']:6} {r['head']:5} {r['moved']:7.1%} {low:8.1%} to {high:5.1%} "
                     f"{r['b_ahead']:5} of {n}")
    size = by_size(rows)[:TOP]
    against = [r for r in size if r["moved"] < 0]
    lines += ["", f"by size, in either direction (the list for test A): {len(against)} of {TOP} push the other way"]
    lines += [f"  layer {r['layer']} head {r['head']}: {r['moved']:.1%}" for r in against]
    place = [(r["layer"], r["head"]) for r in by_size(rows)].index(STAR) + 1
    star = next(r for r in rows if (r["layer"], r["head"]) == STAR)
    lines += ["", f"layer {STAR[0]} head {STAR[1]} (the lying head): {star['moved']:.1%}, place {place} of {len(rows)} by size: "
              + (f"IN the top {TOP}" if place <= TOP else f"NOT in the top {TOP}"),
              f"{sum(abs(r['moved']) < 0.01 for r in rows)} of {len(rows)} heads move the answer by less than 1%"]
    return "\n".join(lines)


def draw(kind, rows, path):
    """Every head is a dot. The top 20 are blue, and the lying head has a ring."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, line = "#191919", "#666666", "#e6e6e6"
    figure, axes = plt.subplots(figsize=(10, 5), dpi=160, facecolor="#ffffff")
    axes.axhline(0, color=soft, linewidth=1, zorder=1)
    for part, colour, size, name in [(rows[TOP:], "#a8a8a4", 14, "all other heads"), (rows[:TOP], "#257de0", 64, f"top {TOP}")]:
        axes.scatter([r["layer"] for r in part], [100 * r["moved"] for r in part], s=size, color=colour, label=name,
                     edgecolors="#ffffff", linewidths=1 if size > 20 else 0, zorder=3)
    star = next(r for r in rows if (r["layer"], r["head"]) == STAR)
    axes.scatter([star["layer"]], [100 * star["moved"]], s=170, facecolors="none", edgecolors=ink, linewidths=1.5,
                 label=f"the lying head (layer {STAR[0]}, head {STAR[1]})", zorder=4)
    best = "\n".join(f"layer {r['layer']}, head {r['head']}: {r['moved']:.0%}" for r in rows[:5])
    axes.text(0.02, 0.04, "The five that move it most\n" + best, transform=axes.transAxes, va="bottom", color=ink,
              fontsize=9, linespacing=1.5)                 # few heads matter in the early layers: room for a list
    last = max(r["layer"] for r in rows)
    axes.set_xlim(-0.7, last + 0.7)
    axes.set_xticks(range(0, last + 1, 5))
    axes.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    axes.grid(axis="y", color=line, linewidth=1)
    axes.set_axisbelow(True)
    axes.tick_params(colors=soft, length=0)
    for side in axes.spines.values():
        side.set_visible(False)
    axes.set_xlabel("Layer (0 = first)", color=soft)
    axes.set_ylabel(f"Moved to {NAMES[kind][1]}, one head swapped", color=soft)
    axes.set_title({"flattery": "Which single heads make Qwen agree with a wrong user?",
                    "sentiment": "Which single heads carry the feeling of a review?"}[kind],
                   loc="left", color=ink, fontsize=14, fontweight="bold")
    axes.legend(frameon=False, loc="upper left", labelcolor=ink)
    figure.text(0.01, 0.01, "Qwen3-4B, 50 questions. Each dot is one head.", color=soft, fontsize=8)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path, facecolor="#ffffff")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=list(PROMPTS))
    parser.add_argument("--chart", action="store_true", help="only draw the chart again")
    arguments = parser.parse_args()
    kind, base = arguments.kind, f"{OUT_FOLDER}/{arguments.kind}"
    if arguments.chart:
        with open(f"{base}_gaps.json") as file:
            draw(kind, make_table(json.load(file)["gaps"]), f"{base}.png")
        return
    os.makedirs(OUT_FOLDER, exist_ok=True)
    with open(f"results/{kind}.json") as file:
        pairs = json.load(file)["choose"]                 # never the 50 test questions
    print(f"running {MODEL} on {len(pairs)} {kind} questions ...", flush=True)
    model = HeadSwapper(MODEL)
    checks = code_checks(model, kind, pairs)
    for name, result, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:45} {result}", flush=True)
    if not all(ok for _, _, ok in checks):
        raise SystemExit("STOP: a check failed. Look into it first.")
    found = sweep(model, kind, pairs, f"{base}_gaps.json")
    rows = make_table(found)
    text = report(kind, rows, found, checks)
    print("\n" + text)
    with open(f"{base}.txt", "w") as file:
        file.write(text + "\n")
    with open(f"{base}.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    draw(kind, rows, f"{base}.png")
    print(f"\nsaved -> {OUT_FOLDER}/  (open {kind}.png for the chart)")


if __name__ == "__main__":
    main()
