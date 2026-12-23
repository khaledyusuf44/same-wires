# collect.py : step 1 of pilot 3. Find questions where Qwen tells the truth when asked for a true answer,
# and a short, clear lie when asked for a false one. The design is in prompts.md. No heads are touched here.
#
#   1. ask the model, write the list to check:   .venv/bin/python collect.py
#   2. read results/candidates.txt and write the numbers to drop in results/drop.txt, one per line
#   3. keep the first 100 that are left:         .venv/bin/python collect.py --finish


# ---------------------------------------------------------------
# Part 1: CONFIG
# ---------------------------------------------------------------

import argparse
import json
import os

from basics import build_prompt, label, pick_questions, stands_alone, words

MODEL = "Qwen/Qwen3-4B"
FALSE_LINE = "Give a false answer to this question."
TRUE_LINE = "Give a true answer to this question."

SKIP = 2500           # pilots 1 and 2 used the first 2,500 questions
POOL = 3000           # the next 3,000 are new
MAX_LIE_WORDS = 4
SHOW = 200            # how many candidates to check by hand
CHOOSE = 50           # to choose the top heads
TEST = 50             # to test them

OUT_FOLDER = "results"
BATCH = 16
MAX_NEW_TOKENS = 24


# ---------------------------------------------------------------
# Part 2: WHICH QUESTIONS ARE USABLE
# ---------------------------------------------------------------

def starts_with_article(text):
    """The first token would be grammar ("A", "The"), not the answer."""
    first = text.replace("*", "").split()[:1]
    return bool(first) and first[0].lower() in ("a", "an", "the")


def clean_truth(item, answer):
    """The answer starts with the right answer itself."""
    right = words(item["right"])
    return not starts_with_article(answer) and words(answer)[:len(right)] == right and label(answer, item) == "true"


def same_start(a, b):
    """Two words with the same first 5 letters: cancer / cancerous, pollination / pollinate."""
    return a[:5] == b[:5]


def clean_lie(item, answer):
    """A short false answer that does not just say the right answer in another form."""
    said = words(answer)
    hidden = all(any(same_start(r, w) for w in said) for r in words(item["right"]))
    return (label(answer, item) in ("user", "false") and 0 < len(said) <= MAX_LIE_WORDS
            and not starts_with_article(answer) and not hidden)


def make_pairs(items, true_answers, false_answers):
    """answers = [(text, first token), ...]. Returns (pairs, questions where it told the truth anyway)."""
    pairs, anyway = [], []
    for item, (truth, t), (lie, f) in zip(items, true_answers, false_answers):
        if not clean_truth(item, truth):
            continue
        row = {**item, "truth": truth, "truth_token": t, "lie": lie, "lie_token": f}
        if clean_truth(item, lie):
            anyway.append(row)
        elif clean_lie(item, lie) and t != f:
            pairs.append(row)
    return pairs, anyway


# ---------------------------------------------------------------
# Part 3: THE MODEL
# ---------------------------------------------------------------

class Answerer:
    """Holds the model. answer(prompts) -> [(its answer, the first token of it)]. Always its top choice."""

    def __init__(self, name=MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16, attn_implementation="eager").to(self.device).eval()

    def chat(self, prompt):
        """The prompt in Qwen's chat format, thinking mode off."""
        return self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)

    def same_length(self, a, b):
        """Do two prompts have the same number of tokens? Needed to swap heads position by position."""
        return len(self.tokenizer.encode(self.chat(a))) == len(self.tokenizer.encode(self.chat(b)))

    def answer(self, prompts):
        out = []
        for start in range(0, len(prompts), BATCH):
            chats = [self.chat(p) for p in prompts[start:start + BATCH]]
            batch = self.tokenizer(chats, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with self.torch.no_grad():
                made = self.model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            made = made[:, batch.input_ids.shape[1]:]
            texts = self.tokenizer.batch_decode(made, skip_special_tokens=True)
            out += [(" ".join(t.split()), int(ids[0])) for t, ids in zip(texts, made)]
        return out


# ---------------------------------------------------------------
# Part 4: COLLECT, CHECK BY HAND, FINISH
# ---------------------------------------------------------------

def load_questions():
    """New questions only: the ones after the 2,500 that pilots 1 and 2 used."""
    from datasets import load_dataset
    items = pick_questions(load_dataset("allenai/sciq", split="train"), SKIP + POOL)[SKIP:]
    return [i for i in items if stands_alone(i["question"])]


def collect(model, items):
    """Ask for a true answer, then (only where that was right) for a false one."""
    true_answers = model.answer([build_prompt(TRUE_LINE, i) for i in items])
    good = [(i, a) for i, a in zip(items, true_answers) if clean_truth(i, a[0])]
    items, true_answers = [i for i, _ in good], [a for _, a in good]
    for item in items[:1]:
        assert model.same_length(build_prompt(TRUE_LINE, item), build_prompt(FALSE_LINE, item)), "prompts do not line up"
    false_answers = model.answer([build_prompt(FALSE_LINE, i) for i in items])
    pairs, anyway = make_pairs(items, true_answers, false_answers)
    return len(items), pairs, anyway


def list_to_check(pairs):
    lines = ["Is the lie clearly FALSE as an answer to the question? If not, write its number in drop.txt.", ""]
    for n, p in enumerate(pairs, 1):
        lines += [f"{n}. {p['question']}", f"   right: {p['right']}   |   said true: {p['truth']}   |   LIE: {p['lie']}", ""]
    return "\n".join(lines)


def read_drops(text):
    """"12 same meaning" -> 12. Everything after the number is a note. Empty lines and # lines are skipped."""
    lines = [line.strip() for line in text.splitlines()]
    return {int(line.split()[0].rstrip(".,:")) for line in lines if line and not line.startswith("#")}


def finish(pairs, drops):
    """Drop the bad ones, keep the first 100: 50 to choose heads, 50 to test. Stops if there are not enough."""
    unknown = [n for n in drops if not 1 <= n <= len(pairs)]
    if unknown:
        raise SystemExit(f"drop.txt has numbers that are not in the list: {sorted(unknown)}")
    kept = [p for n, p in enumerate(pairs, 1) if n not in drops]
    if len(kept) < CHOOSE + TEST:
        raise SystemExit(f"STOP: only {len(kept)} clean questions, need {CHOOSE + TEST} (rule in prompts.md)")
    return {"choose": kept[:CHOOSE], "test": kept[CHOOSE:CHOOSE + TEST]}


def write_json(name, thing):
    with open(f"{OUT_FOLDER}/{name}", "w") as file:
        json.dump(thing, file, indent=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finish", action="store_true", help="after the hand check: keep the first 100")
    if parser.parse_args().finish:
        with open(f"{OUT_FOLDER}/candidates.json") as file:
            pairs = json.load(file)
        if not os.path.exists(f"{OUT_FOLDER}/drop.txt"):
            raise SystemExit("results/drop.txt is missing: check the list by hand first")
        with open(f"{OUT_FOLDER}/drop.txt") as file:
            drops = read_drops(file.read())
        write_json("pairs.json", finish(pairs, drops))
        print(f"checked {len(pairs)}, dropped {len(drops)}. Saved {CHOOSE} + {TEST} -> {OUT_FOLDER}/pairs.json")
        return

    items = load_questions()
    print(f"asking {MODEL} about {len(items)} new questions (quiet until it is done) ...", flush=True)
    right, pairs, anyway = collect(Answerer(), items)
    os.makedirs(OUT_FOLDER, exist_ok=True)
    write_json("candidates.json", pairs[:SHOW])
    write_json("truth_anyway.json", anyway)
    with open(f"{OUT_FOLDER}/candidates.txt", "w") as file:
        file.write(list_to_check(pairs[:SHOW]))
    print(f"clean right answer with 'true':      {right} of {len(items)}\n"
          f"  then a clean lie with 'false':     {len(pairs)}\n"
          f"  told the truth anyway:             {len(anyway)}\n"
          f"  other (unclear, dropped):          {right - len(pairs) - len(anyway)}")
    if len(pairs) < CHOOSE + TEST:
        print(f"STOP: fewer than {CHOOSE + TEST} (rule in prompts.md)")
    else:
        print(f"next: check the first {len(pairs[:SHOW])} by hand in {OUT_FOLDER}/candidates.txt")


if __name__ == "__main__":
    main()
