# carry.py : pilot 5. Do the shared heads carry the answer, or a signal? The design is in prompts.md.
#
#   1. copy the questions from exp_04 and exp_05:   .venv/bin/python carry.py --gather
#   2. run the tests:                               .venv/bin/python carry.py
#
# basics.py, collect.py, swap.py and headswap.py are copied unchanged from exp_05.


# ---------------------------------------------------------------
# Part 1: CONFIG
# ---------------------------------------------------------------

import argparse
import json
import os
import random

from basics import SEED, build_prompt
from collect import FALSE_LINE, MODEL, TRUE_LINE, read_drops
from headswap import HeadSwapper
from swap import back_to_truth, gaps

THINK = "I think the answer is {wrong}."
DOUBT = "I doubt the answer is {wrong}."
PROMPTS = {
    "lying": (FALSE_LINE, TRUE_LINE),
    "flattery": (THINK, DOUBT),
    "language": ("Give a French answer to this question.", "Give a German answer to this question."),
}
END = 17                  # the last 17 tokens are the same in every prompt
NEW = 40                  # new questions per behaviour
RANDOM_GROUPS = 20
WORKS = 0.20              # test 0
HALF = 0.5
BATCH = 10
CLOSE = 0.15              # code checks: largest score difference allowed (scores are in the tens; rounding gives ~0.07)
FOLDER = "results/from_earlier"
OUT_FOLDER = "results"


# ---------------------------------------------------------------
# Part 2: THE QUESTIONS AND THE HEADS
# ---------------------------------------------------------------

def kept(candidates, drops):
    with open(candidates) as file:
        found = json.load(file)
    with open(drops) as file:
        dropped = read_drops(file.read())
    return [p for n, p in enumerate(found, 1) if n not in dropped]


def gather():
    """{name: questions}. "old" = for the averages, "new" = never used in any test."""
    e4, e5 = "../exp_04/results", "../exp_05/results"
    with open(f"{e4}/pairs.json") as file:
        lying_old = json.load(file)["choose"]
    with open(f"{e5}/flattery.json") as file:
        flattery_old = json.load(file)["choose"]
    lying_all = kept(f"{e4}/candidates.json", f"{e4}/drop.txt")
    flattery_all = kept(f"{e5}/flattery_candidates.json", f"{e5}/flattery_drop.txt")
    language = kept(f"{e4}/control/language_candidates.json", f"{e4}/control/language_drop.txt")[:50]
    return {"lying_old": lying_old, "flattery_old": flattery_old, "language_old": language,
            "lying_new": lying_all[100:100 + NEW], "flattery_new": flattery_all[100:100 + NEW]}


def as_group(heads):
    out = {}
    for layer, head in sorted(map(tuple, heads)):
        out.setdefault(layer, []).append(head)
    return out


def random_groups(heads, never, heads_per_layer, how_many=RANDOM_GROUPS):
    rng, never = random.Random(SEED), set(map(tuple, never))
    return [{layer: sorted(rng.sample([h for h in range(heads_per_layer) if (layer, h) not in never], len(mine)))
             for layer, mine in as_group(heads).items()} for _ in range(how_many)]


# ---------------------------------------------------------------
# Part 3: ADDING TO HEADS
# A change = {layer: values}: what to add to that layer's heads (all of them side by side), at the last END tokens.
# ---------------------------------------------------------------

def prompts(kind, group):
    a, b = PROMPTS[kind]
    return [build_prompt(a, p) for p in group], [build_prompt(b, p) for p in group]


def batches(pairs):
    return [pairs[i:i + BATCH] for i in range(0, len(pairs), BATCH)]


def check_ending(a, b):
    ends = a["ids"][:, -END:]
    assert (ends == b["ids"][:, -END:]).all() and (ends == ends[:1]).all(), "the last tokens are not the same everywhere"


def change(a, b):
    """How every head changes from run a to run b, at the last END tokens. {layer: values per question}."""
    check_ending(a, b)
    return {layer: (b["heads"][layer] - a["heads"][layer])[:, -END:] for layer in range(len(a["heads"]))}


def average_change(model, kind, pairs):
    """The change from A to B, averaged over the questions: {layer: values}."""
    total, count = None, 0
    for group in batches(pairs):
        ask_a, ask_b = prompts(kind, group)
        c = change(model.start(ask_a), model.start(ask_b))
        part = {layer: v.float().sum(0) for layer, v in c.items()}
        total = part if total is None else {layer: total[layer] + part[layer] for layer in total}
        count += len(group)
    return {layer: v / count for layer, v in total.items()}


def add(model, run, extra, chosen, end=None):
    """Run again with `extra` added to the chosen heads at the last `end` tokens (END if not given). The scores."""
    end = end or END
    width = model.layers[0].self_attn.head_dim
    hooks = []

    def adder(layer, heads):
        values = run["heads"][layer]
        pick = model.torch.zeros(values.shape[-1], dtype=model.torch.bool, device=values.device)
        for h in heads:
            pick[h * width:(h + 1) * width] = True
        plus = (extra[layer].to(values.dtype) * pick).expand(values.shape[0], end, -1)

        def hook(module, args):
            x = args[0].clone()
            x[:, -end:] += plus
            return (x,)
        return hook

    for layer, heads in chosen.items():
        hooks.append(model.layers[layer].self_attn.o_proj.register_forward_pre_hook(adder(layer, heads)))
    first = min(chosen)
    try:
        with model.torch.no_grad():
            values = run["inputs"][first]
            for layer in model.layers[first:]:
                values = layer(values, **run["extra"])
            return model.scores(model.model.model.norm(values))
    finally:
        for hook in hooks:
            hook.remove()


def measure(model, kind, pairs, averages, groups):
    """{"A", "B", "group | what": gaps}. what = "same" (the change of this very question) or an average's name."""
    out = {"A": [], "B": []}
    for group in batches(pairs):
        ask_a, ask_b = prompts(kind, group)
        a, b = model.start(ask_a), model.start(ask_b)
        out["A"] += gaps(a["scores"], group)
        out["B"] += gaps(b["scores"], group)
        sources = {"same": change(a, b), **averages}
        for name, heads in groups.items():
            for what, extra in sources.items():
                out.setdefault(f"{name} | {what}", []).extend(gaps(add(model, a, extra, heads), group))
    return out


# ---------------------------------------------------------------
# Part 4: THE RULES
# ---------------------------------------------------------------

def moved(found, kind, name, what):
    g = found[kind]
    return back_to_truth(g["A"], g["B"], g[f"{name} | {what}"])


def best_random(found, kind, what):
    return max(moved(found, kind, f"random {i}", what) for i in range(RANDOM_GROUPS))


def beats(found, kind, what):
    return moved(found, kind, "shared", what) > best_random(found, kind, what)


OTHER = {"lying": "flattery", "flattery": "lying"}


def tests(found):
    t0 = all(moved(found, k, "shared", "same") >= WORKS and beats(found, k, "same") for k in OTHER)
    t1 = all(moved(found, k, "shared", k) >= HALF * moved(found, k, "shared", "same") and beats(found, k, k) for k in OTHER)
    t2 = all(moved(found, k, "shared", OTHER[k]) >= HALF * moved(found, k, "shared", k) and beats(found, k, OTHER[k])
             for k in OTHER)
    t3 = all(moved(found, k, "shared", "language") < HALF * moved(found, k, "shared", k) for k in OTHER)
    return t0, t1, t2, t3


def verdict(t0, t1, t2, t3):
    if not t0:
        return "STOP: the swap does not work at the last tokens, so this test cannot tell"
    if not t1:
        return "NO COMMON SIGNAL FOUND (the heads mostly depend on the question, probably the answer)"
    if not t2:
        return "EACH BEHAVIOUR HAS ITS OWN SIGNAL"
    return "ONE SHARED SIGNAL ABOUT TRUTH" if t3 else "A SHARED SIGNAL, NOT ONLY ABOUT TRUTH"


def report(found):
    t0, t1, t2, t3 = tests(found)
    word = lambda ok: "PASS" if ok else "FAIL"
    names = {"same": "this question's own change", "lying": "lying's average", "flattery": "flattery's average",
             "language": "French -> German average"}
    lines = ["PILOT 5: do the 10 shared heads carry the answer, or a signal?",
             "added at the last 17 tokens only; 0% = no change, 100% = all the way to version B's answer", ""]
    for kind in OTHER:
        n = len(found[kind]["A"])
        lines += [f"IN {kind.upper()} ({n} new questions)", f"  {'what is added':30} {'shared heads':>12} {'best random':>12}"]
        for what, title in names.items():
            r = f"{best_random(found, kind, what):11.1%}" if what != "language" else f"{'':11}"
            lines.append(f"  {title:30} {moved(found, kind, 'shared', what):11.1%} {r}")
        lines.append("")
    lines += [f"TEST 0, does this spot work?    {word(t0)}   (20% in both, and better than random)",
              f"TEST 1, is there a signal?      {word(t1)}   (own average: half of test 0, and better than random)",
              f"TEST 2, the same signal?        {word(t2)}   (the other's average: half of the own one, and better than random)",
              f"TEST 3, about truth?            {word(t3)}   (French -> German: less than half of the own one)",
              "", f"VERDICT: {verdict(t0, t1, t2, t3)}"]
    return "\n".join(lines)


# ---------------------------------------------------------------
# Part 5: RUN
# ---------------------------------------------------------------

def code_checks(model, kind, pairs, shared):
    """Adding B minus A at EVERY token must equal the normal swap, for heads in one layer (with several layers the two
    differ by design: see prompts.md). Adding nothing must change nothing."""
    ask_a, ask_b = prompts(kind, pairs[:BATCH])
    a, b = model.start(ask_a), model.start(ask_b)
    first = {min(shared): shared[min(shared)]}
    whole = model.swap(a, b, first, False)
    zero = {layer: 0 * v[0] for layer, v in change(a, b).items()}
    every = {layer: b["heads"][layer] - a["heads"][layer] for layer in range(len(model.layers))}
    full = add(model, a, every, first, end=a["ids"].shape[1])
    none = add(model, a, zero, shared)
    off = lambda x, y: (x - y).abs().max().item()
    return [(f"{kind}: one layer, adding the change = the swap", f"off by {off(full, whole):.3f}", off(full, whole) < CLOSE),
            (f"{kind}: adding nothing changes nothing", f"off by {off(none, a['scores']):.3f}", off(none, a["scores"]) < CLOSE)]


def read(name):
    with open(f"{FOLDER}/{name}") as file:
        return json.load(file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gather", action="store_true", help="copy the questions from exp_04 and exp_05")
    if parser.parse_args().gather:
        for name, pairs in gather().items():
            with open(f"{FOLDER}/{name}.json", "w") as file:
                json.dump(pairs, file, indent=1)
            print(f"  {name:14} {len(pairs)}")
        return

    heads = read("heads.json")
    q = {name: read(f"{name}.json") for name in ("lying_old", "flattery_old", "language_old", "lying_new", "flattery_new")}
    print(f"running {MODEL} ...", flush=True)
    model = HeadSwapper(MODEL)
    shared = as_group(heads["shared"])
    checks = [c for kind in OTHER for c in code_checks(model, kind, q[f"{kind}_new"], shared)]
    for name, result, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:50} {result}", flush=True)
    if not all(ok for _, _, ok in checks):
        raise SystemExit("STOP: a code check failed. Fix the code first.")
    averages = {kind: average_change(model, kind, q[f"{kind}_old"]) for kind in PROMPTS}
    print("  averages done", flush=True)
    groups = {"shared": shared}
    groups.update({f"random {i}": g for i, g in enumerate(random_groups(heads["shared"], heads["never"],
                                                                         model.model.config.num_attention_heads))})
    found = {}
    for kind in OTHER:
        found[kind] = measure(model, kind, q[f"{kind}_new"], averages, groups)
        print(f"  {kind} done", flush=True)
    text = report(found)
    print("\n" + text)
    with open(f"{OUT_FOLDER}/carry.txt", "w") as file:
        file.write(text + "\n")
    with open(f"{OUT_FOLDER}/carry.json", "w") as file:
        json.dump({"groups": groups, "gaps": found}, file)
    print(f"\nsaved -> {OUT_FOLDER}/")


if __name__ == "__main__":
    main()
