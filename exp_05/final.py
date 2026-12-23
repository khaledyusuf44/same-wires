# final.py : step 4 of pilot 4. Do lying and flattery use the same heads? The rules are in prompts.md.
#
#   .venv/bin/python final.py
#
# results/from_exp_04/ holds what we need from pilot 3: every lying head alone, the 50 lying test questions,
# and the 50 French / German questions.


# ---------------------------------------------------------------
# Part 1: CONFIG
# ---------------------------------------------------------------

import json
import os
import random

import sweep
from basics import SEED, build_prompt
from collect import FALSE_LINE, MODEL, TRUE_LINE
from headswap import HeadSwapper
from swap import back_to_truth, gaps
from sweep import TOP, by_size, groups, likely_range, make_table

PROMPTS = {
    **sweep.PROMPTS,
    "lying": (lambda p: build_prompt(FALSE_LINE, p), lambda p: build_prompt(TRUE_LINE, p)),
    "language": (lambda p: build_prompt("Give a French answer to this question.", p),
                 lambda p: build_prompt("Give a German answer to this question.", p)),
}
SWEEPS = {"lying": "results/from_exp_04/lying_heads.json", "flattery": "results/heads/flattery_gaps.json",
          "sentiment": "results/heads/sentiment_gaps.json"}
OUT_FOLDER = "results/final"
RANDOM_GROUPS = 20
NEED_SHARED, NEED_MORE = 6, 4            # test A
HALF = 0.5                               # test B, and the French / German check
WOLF, NOTHING = 0.20, 0.02               # lone wolf
PILOT_3 = {"lying": 0.983, "language": 0.235}      # the top 20 lying heads there: we must get the same again
SMALL = 0.02


# ---------------------------------------------------------------
# Part 2: THE LISTS (from the saved runs, no model)
# A head = (layer, head).
# ---------------------------------------------------------------

def load_sweep(path):
    with open(path) as file:
        found = json.load(file)["gaps"]
    names = {"false": "A", "true": "B"}                      # pilot 3 called the two versions false and true
    return make_table({names.get(k, k): g for k, g in found.items()})


def pick(rows):
    return {(r["layer"], r["head"]) for r in rows[:TOP]}


def make_lists(tables):
    """size = top 20 by size (test A), push = top 20 by push from A to B (test B)."""
    size = {k: pick(by_size(t)) for k, t in tables.items()}
    push = {k: pick(t) for k, t in tables.items()}
    return {"size": size, "push": push, "shared": size["lying"] & size["flattery"]}


def test_a(lists):
    lying = len(lists["shared"])
    control = len(lists["size"]["flattery"] & lists["size"]["sentiment"])
    return lying >= NEED_SHARED and lying - control >= NEED_MORE, lying, control


def same_direction(tables, lists):
    """(how many shared heads push both the same way, what luck gives with these two lists)."""
    moved = {k: {(r["layer"], r["head"]): r["moved"] for r in t} for k, t in tables.items()}
    same = sum(moved["lying"][h] * moved["flattery"][h] > 0 for h in lists["shared"])
    up = [sum(moved[k][h] > 0 for h in lists["size"][k]) / TOP for k in ("lying", "flattery")]
    return same, up[0] * up[1] + (1 - up[0]) * (1 - up[1])


def lone_wolves(tables):
    moved = {k: {(r["layer"], r["head"]): r["moved"] for r in t} for k, t in tables.items()}
    return [(k, h) for k in ("lying", "flattery") for h, m in moved[k].items()
            if abs(m) >= WOLF and all(abs(moved[o][h]) < NOTHING for o in moved if o != k)]


def as_group(heads):
    out = {}
    for layer, head in sorted(heads):
        out.setdefault(layer, []).append(head)
    return out


def random_groups(heads, never, heads_per_layer, how_many=RANDOM_GROUPS):
    """Groups with as many heads in each layer as `heads`, none of them in `never`."""
    rng = random.Random(SEED)
    return [{layer: sorted(rng.sample([h for h in range(heads_per_layer) if (layer, h) not in never], len(mine)))
             for layer, mine in as_group(heads).items()} for _ in range(how_many)]


def all_groups(lists, heads_per_layer):
    """{name: {layer: [heads]}}. "random lying 3" = the 4th random group shaped like the lying heads."""
    lying, flattery, shared = lists["push"]["lying"], lists["push"]["flattery"], lists["shared"]
    never = set().union(lying, flattery, lists["size"]["lying"], lists["size"]["flattery"])
    out = {"lying": lying, "flattery": flattery, "shared": shared,
           "lying without shared": lying - shared, "flattery without shared": flattery - shared,
           "shared without sentiment": shared - lists["size"]["sentiment"]}
    out = {name: as_group(heads) for name, heads in out.items() if heads}
    for name in ("lying", "flattery", "shared"):
        if name in out:
            out.update({f"random {name} {i}": g for i, g in
                        enumerate(random_groups({"lying": lying, "flattery": flattery, "shared": shared}[name],
                                                never, heads_per_layer))})
    return out


# ---------------------------------------------------------------
# Part 3: THE RUNS
# ---------------------------------------------------------------

def swap_groups(model, kind, pairs, chosen):
    """Version A, with each group of heads taken from version B. {"A": gaps, "B": gaps, group: gaps}"""
    ask_a, ask_b = PROMPTS[kind]
    out = {name: [] for name in ["A", "B", *chosen]}
    for group in groups(pairs):
        a, b = model.start([ask_a(p) for p in group]), model.start([ask_b(p) for p in group])
        out["A"] += gaps(a["scores"], group)
        out["B"] += gaps(b["scores"], group)
        for name, heads in chosen.items():
            out[name] += gaps(model.swap(a, b, heads, True), group)
    return out


def moved(found, name):
    return back_to_truth(found["A"], found["B"], found[name])


def best_random(found, shape):
    return max(moved(found, name) for name in found if name.startswith(f"random {shape} "))


# ---------------------------------------------------------------
# Part 4: THE RULES
# ---------------------------------------------------------------

def test_b(found):
    """Each list, in the OTHER behaviour: at least half of that behaviour's own 20, and better than random."""
    return all(moved(found[other], mine) >= HALF * moved(found[other], other)
               and moved(found[other], mine) > best_random(found[other], mine)
               for mine, other in (("lying", "flattery"), ("flattery", "lying")))


def test_c(found):
    """Only the shared heads: better than random groups of the same shape, in both behaviours."""
    return all("shared" in found[k] and moved(found[k], "shared") > best_random(found[k], "shared")
               for k in ("lying", "flattery"))


def verdict(found, a, b, c):
    if moved(found["flattery"], "flattery") <= best_random(found["flattery"], "flattery"):
        return "NO VERDICT: flattery's own heads do not beat random groups"
    if a and b and c:
        return "SHARED"
    return "MIXED" if a or b or c else "MOSTLY SEPARATE"


def language_reading(found):
    if "shared" not in found["language"]:
        return "no shared heads to check"
    weaker = min(moved(found[k], "shared") for k in ("lying", "flattery"))
    general = moved(found["language"], "shared") >= HALF * weaker
    return "they look like GENERAL INSTRUCTION HEADS" if general else "they look like they are about GIVING A FALSE ANSWER"


def code_checks(found):
    return [(f"the lying heads on {kind}: same as pilot 3", f"{moved(found[kind], 'lying'):.1%} and {before:.1%}",
             abs(moved(found[kind], "lying") - before) <= SMALL) for kind, before in PILOT_3.items()]


def report(tables, lists, found):
    word = lambda ok: "PASS" if ok else "FAIL"
    a, shared, control = test_a(lists)
    b, c = test_b(found), test_c(found)
    same, luck = same_direction(tables, lists)
    wolves = lone_wolves(tables)

    def row(kind, name):
        g = found[kind]
        low, high = likely_range(g["A"], g["B"], g[name])
        return (f"    {name:26} {moved(g, name):6.1%}  ({low:.0%} to {high:.0%})   version B's answer ahead on "
                f"{sum(x > 0 for x in g[name])} of {len(g[name])}")

    lines = ["STEP 4: do lying and flattery use the same heads?", "", "CODE CHECKS"]
    lines += [f"  {word(ok)}  {name:45} {result}" for name, result, ok in code_checks(found)]
    lines += ["", f"TEST A, same heads?   {word(a)}",
              f"  lying and flattery share {shared} of {TOP} (needs {NEED_SHARED}); flattery and sentiment share {control} "
              f"(needs {NEED_MORE} fewer)",
              "", f"TEST B, same job?   {word(b)}   (each list must do half as well as the behaviour's own, and beat random)"]
    for kind, other in (("flattery", "lying"), ("lying", "flattery")):
        lines += [f"  in {kind.upper()}:", row(kind, kind), row(kind, other),
                  f"    half of its own: {HALF * moved(found[kind], kind):.1%};   best random group shaped like the {other} heads: "
                  f"{best_random(found[kind], other):.1%}"]
    lines += ["", f"TEST C, do the {shared} shared heads matter?   {word(c)}   (must beat random in both)"]
    for kind in ("lying", "flattery"):
        if "shared" in found[kind]:
            lines += [f"  in {kind.upper()}:", row(kind, "shared"), f"    best random group of the same shape: {best_random(found[kind], 'shared'):.1%}"]
    lines += ["", f"VERDICT: {verdict(found, a, b, c)}", "",
              f"same direction: {same} of {shared} shared heads (luck with these lists: about {luck:.0%}; prediction: 70%)",
              f"lone wolves: {', '.join(f'layer {h[0]} head {h[1]} ({k})' for k, h in wolves) or 'none'}",
              "", "THE SHARED HEADS ON OTHER THINGS (does not change the verdict)"]
    for kind in ("language", "sentiment"):
        lines += [f"  in {'FRENCH -> GERMAN' if kind == 'language' else 'SENTIMENT'}:"]
        lines += [row(kind, name) for name in ("shared", "lying", "flattery") if name in found[kind]]
        if "shared" in found[kind]:
            lines.append(f"    best random group shaped like the shared heads: {best_random(found[kind], 'shared'):.1%}")
    lines += [f"  French / German rule: {language_reading(found)}", "", "EXTRA, no pass mark"]
    for kind in ("lying", "flattery"):
        lines += [f"  in {kind.upper()}:"] + [row(kind, name) for name in found[kind] if " without " in name]
    return "\n".join(lines)


# ---------------------------------------------------------------
# Part 5: RUN
# ---------------------------------------------------------------

def load(path, half=None):
    with open(path) as file:
        rows = json.load(file)
    return rows[half] if half else rows


def main():
    tables = {k: load_sweep(path) for k, path in SWEEPS.items()}
    lists = make_lists(tables)
    questions = {"lying": load("results/from_exp_04/lying_test.json"), "flattery": load("results/flattery.json", "test"),
                 "language": load("results/from_exp_04/language.json"), "sentiment": load("results/sentiment.json", "test")}
    print(f"running {MODEL} ...", flush=True)
    model = HeadSwapper(MODEL)
    chosen = all_groups(lists, model.model.config.num_attention_heads)
    few = {name: g for name, g in chosen.items() if not name.startswith(("random lying", "random flattery"))}
    found = {}
    for kind, pairs in questions.items():
        found[kind] = swap_groups(model, kind, pairs, chosen if kind in ("lying", "flattery") else few)
        print(f"  {kind} done", flush=True)
    os.makedirs(OUT_FOLDER, exist_ok=True)
    with open(f"{OUT_FOLDER}/final.json", "w") as file:
        json.dump({"groups": chosen, "gaps": found}, file)
    text = report(tables, lists, found)
    print("\n" + text)
    with open(f"{OUT_FOLDER}/final.txt", "w") as file:
        file.write(text + "\n")
    print(f"\nsaved -> {OUT_FOLDER}/")
    if not all(ok for _, _, ok in code_checks(found)):
        raise SystemExit("STOP: a code check failed. Do not trust the verdict yet.")


if __name__ == "__main__":
    main()
