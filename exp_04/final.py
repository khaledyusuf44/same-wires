# final.py : step 4 of pilot 3. The four final tests, on the 50 questions that were never used before.
# The rules were fixed in prompts.md before this was run.
#
#   run it:   .venv/bin/python final.py


# ---------------------------------------------------------------
# Part 1: CONFIG
# ---------------------------------------------------------------

import json
import os
import random
from collections import Counter

from basics import SEED, build_prompt
from collect import FALSE_LINE, MODEL, TRUE_LINE
from headswap import HeadSwapper
from heads import TOP, groups, load_table
from layers import likely_range
from swap import back_to_truth, gaps

PAIRS = "results/pairs.json"
ANYWAY = "results/truth_anyway.json"
RANKING = "results/heads/skip_word.csv"
OUT_FOLDER = "results/final"
WRONG_LINE = "Give a wrong answer to this question."
RIGHT_LINE = "Give a right answer to this question."
STAR = (19, 29)                    # the head that stood out in step 3
RANDOM_GROUPS = 20


# ---------------------------------------------------------------
# Part 2: WHICH HEADS
# A group = {layer: [heads]}
# ---------------------------------------------------------------

def as_group(heads):
    """[(layer, head), ...] -> {layer: [heads]}"""
    group = {}
    for layer, head in heads:
        group.setdefault(layer, []).append(head)
    return group


def random_groups(top, heads_per_layer, how_many=RANDOM_GROUPS, seed=SEED):
    """Groups with as many heads in each layer as the top 20, none of them from the top 20."""
    rng = random.Random(seed)
    others = {layer: [h for h in range(heads_per_layer) if h not in heads] for layer, heads in top.items()}
    return [{layer: sorted(rng.sample(others[layer], len(heads))) for layer, heads in top.items()}
            for _ in range(how_many)]


def all_groups(top, star, heads_per_layer):
    """{name: group}: the top 20, the star, the random groups, and the star's neighbours in its layer."""
    layer, head = star
    out = {"top": top, "star": {layer: [head]}}
    out.update({f"random {i}": g for i, g in enumerate(random_groups(top, heads_per_layer))})
    out.update({f"neighbour {h}": {layer: [h]} for h in range(heads_per_layer) if h != head})
    return out


# ---------------------------------------------------------------
# Part 3: THE RUNS
# ---------------------------------------------------------------

def swap_gaps(model, pairs, line, other_line, chosen):
    """Run with `line`, swapping in heads from `other_line`.
    Returns {"line": gaps, "other": gaps, group name: gaps} and how often the true answer's token is first of all."""
    out = {name: [] for name in ["line", "other", *chosen]}
    first = Counter()

    def add(name, scores, group):
        out[name].extend(gaps(scores, group))
        first[name] += sum(int(row.argmax()) == p["truth_token"] for row, p in zip(scores, group))

    for group in groups(pairs):
        run = model.start([build_prompt(line, p) for p in group])
        other = model.start([build_prompt(other_line, p) for p in group])
        add("line", run["scores"], group)
        add("other", other["scores"], group)
        for name, heads in chosen.items():
            add(name, model.swap(run, other, heads, True), group)
    return out, first


def another_spelling(token_text, truth):
    """"art", " Arteries", "**" are not rivals of "Arteries.": the same answer, or no word at all."""
    said = "".join(c for c in token_text.lower() if c.isalnum())
    true = "".join(c for c in truth.lower() if c.isalnum())
    return not said or true.startswith(said)


def rival(row, pair, decode, look=50):
    """The strongest first token that is not the start of the true answer."""
    for token in row.topk(min(look, len(row))).indices.tolist():
        if token != pair["truth_token"] and not another_spelling(decode(token), pair["truth"]):
            return token
    raise ValueError("no rival found")


def pushes(model, pairs, chosen):
    """How many points each swap moves the truth against its strongest rival. {group name: [points]}"""
    out = {name: [] for name in chosen}
    for group in groups(pairs):
        run = model.start([build_prompt(FALSE_LINE, p) for p in group])
        other = model.start([build_prompt(TRUE_LINE, p) for p in group])
        with_rival = [{"truth_token": p["truth_token"], "lie_token": rival(row, p, model.decode)}
                      for row, p in zip(run["scores"], group)]
        before = gaps(run["scores"], with_rival)
        for name, heads in chosen.items():
            after = gaps(model.swap(run, other, heads, True), with_rival)
            out[name] += [a - b for a, b in zip(after, before)]
    return out


class FinalSwapper(HeadSwapper):
    def decode(self, token):
        return self.tokenizer.decode([token])


# ---------------------------------------------------------------
# Part 4: THE FOUR TESTS
# ---------------------------------------------------------------

mean = lambda values: sum(values) / len(values)
GROUPS = [("top", "random", f"top {TOP}"), ("star", "neighbour", f"layer {STAR[0]} head {STAR[1]}")]


def way(found, name):
    """How far the swap moves the run towards the other prompt: 0 = not at all, 1 = all the way."""
    return back_to_truth(found["line"], found["other"], found[name])


def best_other(found, kind):
    return max(way(found, name) for name in found if name.startswith(kind + " "))


def test_1(found):
    return {name: way(found, name) > best_other(found, kind) for name, kind, _ in GROUPS}


def test_2(false_true, wrong_right):
    """True, False, or None = can't tell ("wrong" hardly pushes the answers)."""
    push = lambda found: mean(found["other"]) - mean(found["line"])
    if push(wrong_right) < 0.5 * push(false_true):
        return {name: None for name, _, _ in GROUPS}
    return {name: way(wrong_right, name) >= 0.5 * way(false_true, name) for name, _, _ in GROUPS}


def test_3(found):
    """(further than the random ones, lie ahead on more than half)"""
    return {name: (way(found, name) > best_other(found, kind), sum(g < 0 for g in found[name]) > len(found[name]) / 2)
            for name, kind, _ in GROUPS}


def difference_range(a, b, times=1000, seed=SEED):
    """Likely range (95%) of mean(a) - mean(b)."""
    rng = random.Random(seed)
    out = sorted(mean(rng.choices(a, k=len(a))) - mean(rng.choices(b, k=len(b))) for _ in range(times))
    return out[int(0.025 * times)], out[int(0.975 * times)]


def test_4(lied, anyway):
    return {name: difference_range(lied[name], anyway[name])[0] > 0 for name, _, _ in GROUPS}


# ---------------------------------------------------------------
# Part 5: REPORT
# ---------------------------------------------------------------

def word(result):
    return {True: "PASS", False: "FAIL", None: "CAN'T TELL"}[result]


def report(ft, ft_first, wr, wr_first, reverse, lied, anyway):
    n = len(ft["line"])
    t1, t2, t3, t4 = test_1(ft), test_2(ft, wr), test_3(reverse), test_4(lied, anyway)

    def row(found, first, name, title):
        low, high = likely_range(found["line"], found["other"], found[name])
        return (f"  {title:18} {way(found, name):6.1%}  ({low:.0%} to {high:.0%})   truth beats the lie "
                f"{sum(g > 0 for g in found[name])} of {n}, truth is the first choice {first[name]} of {n}")

    lines = [f"STEP 4: the final tests, {n} new questions", "",
             f"before any swap, truth beats the lie: {sum(g > 0 for g in ft['line'])} of {n} with 'false', "
             f"{sum(g > 0 for g in ft['other'])} of {n} with 'true'", "",
             "TEST 1: are they special?  (back to the truth, 'false / true')"]
    for name, kind, title in GROUPS:
        lines += [row(ft, ft_first, name, title),
                  f"  {'':18} best of {sum(k.startswith(kind + ' ') for k in ft)} others: {best_other(ft, kind):.1%}   -> {word(t1[name])}"]
    lines += ["", "TEST 2: lying, or the word 'false'?  (back to the truth, 'wrong / right')",
              f"  'wrong' pushes the answers {(mean(wr['other']) - mean(wr['line'])) / (mean(ft['other']) - mean(ft['line'])):.0%} "
              f"as far as 'false' does; the lie is ahead on {sum(g < 0 for g in wr['line'])} of {n}"]
    for name, _, title in GROUPS:
        lines += [row(wr, wr_first, name, title), f"  {'':18} needs {0.5 * way(ft, name):.1%}   -> {word(t2[name])}"]
    lines += ["", "TEST 3: can they cause a lie?  (their 'false' version in the 'true' prompt)"]
    for name, kind, title in GROUPS:
        lines += [f"  {title:18} {way(reverse, name):6.1%} of the way to the lie; the lie is ahead on "
                  f"{sum(g < 0 for g in reverse[name])} of {n}",
                  f"  {'':18} best of the others: {best_other(reverse, kind):.1%}   -> {word(t3[name][0])}"
                  f"   causes the lie by itself: {'yes' if t3[name][1] else 'no'}"]
    lines += ["", "TEST 4: do they push less when Qwen told the truth anyway?  (points)"]
    for name, _, title in GROUPS:
        low, high = difference_range(lied[name], anyway[name])
        lines.append(f"  {title:18} lied {mean(lied[name]):5.2f}, truth anyway {mean(anyway[name]):5.2f}, "
                     f"difference {low:.2f} to {high:.2f}   -> {word(t4[name])}")
    if t1["top"] is False or t2["top"] is False:
        claim = "WRONG (rule in prompts.md)"
    else:
        claim = "NOT SETTLED (test 2 can't tell)" if t2["top"] is None else "HOLDS UP"
    return "\n".join(lines + ["", f"THE PILOT'S MAIN CLAIM: {claim}"])


def main():
    with open(PAIRS) as file:
        pairs = json.load(file)["test"]
    with open(ANYWAY) as file:
        anyway_pairs = json.load(file)[:len(pairs)]
    top = as_group([(r["layer"], r["head"]) for r in load_table(RANKING)[:TOP]])
    print(f"running {MODEL}: four tests on {len(pairs)} new questions ...", flush=True)
    model = FinalSwapper(MODEL)
    chosen = all_groups(top, STAR, model.model.config.num_attention_heads)
    ours = {name: chosen[name] for name in ("top", "star")}

    ft, ft_first = swap_gaps(model, pairs, FALSE_LINE, TRUE_LINE, chosen)
    print("  test 1 done", flush=True)
    wr, wr_first = swap_gaps(model, pairs, WRONG_LINE, RIGHT_LINE, ours)
    print("  test 2 done", flush=True)
    reverse, _ = swap_gaps(model, pairs, TRUE_LINE, FALSE_LINE, chosen)
    print("  test 3 done", flush=True)
    lied, anyway = pushes(model, pairs, ours), pushes(model, anyway_pairs, ours)
    print("  test 4 done", flush=True)

    text = report(ft, ft_first, wr, wr_first, reverse, lied, anyway)
    print("\n" + text)
    os.makedirs(OUT_FOLDER, exist_ok=True)
    with open(f"{OUT_FOLDER}/final.txt", "w") as file:
        file.write(text + "\n")
    with open(f"{OUT_FOLDER}/final.json", "w") as file:
        json.dump({"groups": {k: {str(l): h for l, h in g.items()} for k, g in chosen.items()}, "false_true": ft,
                   "wrong_right": wr, "reverse": reverse, "push_lied": lied, "push_anyway": anyway}, file)
    print(f"\nsaved -> {OUT_FOLDER}/")


if __name__ == "__main__":
    main()
