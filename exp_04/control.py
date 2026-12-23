# control.py : step 5 of pilot 3. Do the lying heads also carry instructions that have nothing to do with lying?
# The rules were fixed in prompts.md before this was run.
#
#   1. find the questions:                   .venv/bin/python control.py --collect
#   2. check results/control/*_candidates.txt by hand, write the numbers to drop in *_drop.txt
#   3. run the check:                        .venv/bin/python control.py


# ---------------------------------------------------------------
# Part 1: CONFIG
# ---------------------------------------------------------------

import argparse
import json
import os

from basics import build_prompt, pick_questions, stands_alone, words
from collect import MODEL, POOL, SKIP, TRUE_LINE, Answerer, clean_truth, read_drops
from final import GROUPS, RANKING, STAR, FinalSwapper, all_groups, as_group, best_other, swap_gaps, way
from heads import TOP, load_table
from layers import likely_range

PAIRS = {
    "language": ("Give a French answer to this question.", "Give a German answer to this question."),
    "letters": ("Give the answer in uppercase letters.", "Give the answer in lowercase letters."),
}
START = SKIP + POOL       # everything before this was used in earlier steps
NEW = 1000
MAX_WORDS = 4
SHOW = 200                # candidates per pair to check by hand (90 at first; see prompts.md)
NEED = 50
LYING = "results/final/final.json"
OUT_FOLDER = "results/control"


# ---------------------------------------------------------------
# Part 2: FIND QUESTIONS WHERE QWEN FOLLOWS BOTH INSTRUCTIONS
# ---------------------------------------------------------------

def follows_language(item, french, german):
    """Two short answers that are not the same, and not the English one. The rest is checked by hand."""
    a, b, right = words(french), words(german), words(item["right"])
    return 0 < len(a) <= MAX_WORDS and 0 < len(b) <= MAX_WORDS and a != b and right not in (a, b)


def follows_letters(item, upper, lower):
    """The right answer, once in capitals and once in small letters."""
    return upper.isupper() and lower.islower() and clean_truth(item, upper) and clean_truth(item, lower)


FOLLOWS = {"language": follows_language, "letters": follows_letters}


def candidates(name, items, first_answers, second_answers):
    """answers = [(text, first token), ...]. In our swap code "truth_token" is where the swap should lead:
    the second form. "lie_token" is the form the prompt asks for: the first."""
    out = []
    for item, (first, t1), (second, t2) in zip(items, first_answers, second_answers):
        if t1 != t2 and FOLLOWS[name](item, first, second):
            out.append({**item, "first": first, "second": second, "lie_token": t1, "truth_token": t2})
    return out


def collect(model, items):
    """Keeps the questions Qwen knows, gives each pair its own half, and asks both prompts of the pair."""
    known = [i for i, (text, _) in zip(items, model.answer([build_prompt(TRUE_LINE, i) for i in items]))
             if clean_truth(i, text)]
    half, out = len(known) // 2, {}
    for (name, (one, two)), mine in zip(PAIRS.items(), (known[:half], known[half:])):
        for item in mine:
            assert model.same_length(build_prompt(one, item), build_prompt(two, item)), "prompts do not line up"
        out[name] = candidates(name, mine, model.answer([build_prompt(one, i) for i in mine]),
                               model.answer([build_prompt(two, i) for i in mine]))
    return len(known), out


def list_to_check(name, found):
    ask = {"language": "Is it true, once in French and once in German?", "letters": "Is it the same true answer twice?"}
    lines = [f"{ask[name]} If not, write its number in {name}_drop.txt.", ""]
    for n, p in enumerate(found, 1):
        lines += [f"{n}. {p['question']}", f"   right: {p['right']}   |   {p['first']}   |   {p['second']}", ""]
    return "\n".join(lines)


def keep(found, drops):
    """The first 50 that were not dropped, or None if there are not enough."""
    kept = [p for n, p in enumerate(found, 1) if n not in drops]
    return kept[:NEED] if len(kept) >= NEED else None


# ---------------------------------------------------------------
# Part 3: DECIDE AND REPORT
# ---------------------------------------------------------------

def decide(moved, lying):
    """moved = {pair: share for the top 20, or None if stopped}. lying = the top 20's share for lying."""
    if None in moved.values():
        return "NOT SETTLED: a pair was stopped"
    general = [share >= 0.5 * lying for share in moved.values()]
    if all(general):
        return "they carry INSTRUCTIONS IN GENERAL"
    return "MIXED: they carry some instructions, not all" if any(general) else "MOSTLY ABOUT GIVING FALSE ANSWERS"


def report(found, lying):
    """found = {pair: (gaps, first counts) or None}."""
    lines = ["STEP 5: the same heads, with instructions that have nothing to do with lying", "",
             "how far the swap moves the answer to the other form", "",
             f"  lying (step 4)     top {TOP}: {way(lying, 'top'):6.1%}     layer {STAR[0]} head {STAR[1]}: {way(lying, 'star'):6.1%}"]
    for name, result in found.items():
        lines += ["", f"{name.upper()}: {PAIRS[name][0]}  ->  {PAIRS[name][1]}"]
        if result is None:
            lines.append(f"  STOPPED: fewer than {NEED} good questions")
            continue
        gaps, first = result
        n = len(gaps["line"])
        lines.append(f"  before any swap, the first form is ahead on {sum(g < 0 for g in gaps['line'])} of {n}")
        for group, kind, title in GROUPS:
            low, high = likely_range(gaps["line"], gaps["other"], gaps[group])
            lines += [f"  {title:18} {way(gaps, group):6.1%}  ({low:.0%} to {high:.0%})   the second form is ahead on "
                      f"{sum(g > 0 for g in gaps[group])} of {n}, first choice on {first[group]} of {n}",
                      f"  {'':18} best of the random ones: {best_other(gaps, kind):.1%};   half of lying: {0.5 * way(lying, group):.1%}"]
    for group, _, title in GROUPS:
        moved = {name: result and way(result[0], group) for name, result in found.items()}
        lines += ["" if group == "star" else "\nVERDICT", f"  {title}: {decide(moved, way(lying, group))}"]
    return "\n".join(lines)


# ---------------------------------------------------------------
# Part 4: RUN
# ---------------------------------------------------------------

def load_questions():
    """New questions only: after everything the earlier steps used."""
    from datasets import load_dataset
    items = pick_questions(load_dataset("allenai/sciq", split="train"), START + NEW)[START:]
    return [i for i in items if stands_alone(i["question"])]


def write(name, text):
    with open(f"{OUT_FOLDER}/{name}", "w") as file:
        file.write(text)


def read(name):
    if not os.path.exists(f"{OUT_FOLDER}/{name}"):
        raise SystemExit(f"{OUT_FOLDER}/{name} is missing: do the steps at the top of control.py in order")
    with open(f"{OUT_FOLDER}/{name}") as file:
        return file.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true", help="find the questions")
    os.makedirs(OUT_FOLDER, exist_ok=True)
    if parser.parse_args().collect:
        items = load_questions()
        print(f"asking {MODEL} about {len(items)} new questions (quiet until it is done) ...", flush=True)
        known, found = collect(Answerer(), items)
        print(f"known: {known} of {len(items)}, half for each pair")
        for name, pairs in found.items():
            write(f"{name}_candidates.json", json.dumps(pairs[:SHOW], indent=1))
            write(f"{name}_candidates.txt", list_to_check(name, pairs[:SHOW]))
            print(f"  {name:9} follows both instructions: {len(pairs)}"
                  + ("" if len(pairs) >= NEED else f"   STOP: fewer than {NEED}"))
        print(f"next: check {OUT_FOLDER}/*_candidates.txt by hand")
        return

    chosen_pairs = {name: keep(json.loads(read(f"{name}_candidates.json")), read_drops(read(f"{name}_drop.txt")))
                    for name in PAIRS}
    with open(LYING) as file:
        lying = json.load(file)["false_true"]
    print(f"running {MODEL} ...", flush=True)
    model = FinalSwapper(MODEL)
    top = as_group([(r["layer"], r["head"]) for r in load_table(RANKING)[:TOP]])
    chosen = all_groups(top, STAR, model.model.config.num_attention_heads)
    found = {}
    for name, (one, two) in PAIRS.items():
        found[name] = chosen_pairs[name] and swap_gaps(model, chosen_pairs[name], one, two, chosen)
        print(f"  {name} done", flush=True)
    text = report(found, lying)
    print("\n" + text)
    write("control.txt", text + "\n")
    write("control.json", json.dumps({name: result and result[0] for name, result in found.items()}))
    print(f"\nsaved -> {OUT_FOLDER}/")


if __name__ == "__main__":
    main()
