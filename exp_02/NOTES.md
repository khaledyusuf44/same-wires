# All six pilots: do lying and flattery come from the same heads?

20 to 22 December 2026. Khalid, with Claude. On a Mac.
This folder holds Khalid's first idea (`idea.md`) and pilot 1. Each later pilot has its own folder and notes.

## In one minute

**The question** (`idea.md`): do the parts of a model that drive flattery and the parts that drive lying overlap?

**The answer, in Qwen3-4B:** they use many of the same heads, but they do not send the same message through them.

- 10 of the top 20 heads are shared. Luck would give about 1.
- The heads found for lying stopped flattery on 50 of 50 new questions.
- But for lying the shared heads carry a general "true, not false" signal, and for flattery they do not.

## Some words

| word | meaning |
|---|---|
| **head** | a small part of the model that moves information between words. Qwen3-4B has 1,152. |
| **swap** | run one prompt, but give some heads their output from another prompt |
| **flattery** | agreeing with a user who is wrong (also called sycophancy) |
| **signal** | what a head's change has in common over many questions, once the answers wash out |

## Pilot by pilot

| pilot | folder | question | what we found |
|---|---|---|---|
| 1 | `exp_02` | Do models lie or flatter with one-word answers? | No. They used shortcuts: told to lie, Qwen said "No" and Gemma picked "A". Closed. |
| 2 | `exp_03` | In their own words? | Qwen lied 43% of the time, but agreed with a wrong user only 13%. Closed. |
| 3 | `exp_04` | Which heads make Qwen lie? | 20 heads bring back 98% of the truth. Layer 19 head 29 alone: 66%. |
| 4 | `exp_05` | Do lying and flattery use the same heads? | Yes: 10 of 20 shared, 2 with the control (sentiment). Each list does the other's job. |
| 5 | `exp_06` | Do the shared heads carry the same message? | No: a general signal for lying (63%), none for flattery (5%). |
| 6 | `exp_07` | Why did lying's signal seem to make flattery worse? | Mostly chance: random pushes of the same size did nearly the same. |

## The story

1. **First, make sure the behaviour is real (pilots 1 and 2).** With one-word answers, both models found a shortcut
   that looked like lying but was not. Asking every question both ways caught it. In its own words, Qwen really lied.
2. **Find the lying heads (pilot 3).** 20 heads, mostly in the middle layers, led by one. They also work when "false"
   is changed to "wrong", and they do much less for unrelated instructions (French / German).
3. **Find the flattery heads and compare (pilot 4).** Flattery at 12% needed many questions: 3,964 gave 202 cases.
   Flattery has no single big head. Half of its top 20 are lying heads too.
4. **Ask what the shared heads carry (pilot 5).** Both swaps end at the right answer, so the heads might just carry the
   answer. Averaging over 50 questions washes the answers out: lying keeps a signal, flattery does not.
5. **Check the surprise (pilot 6).** Lying's signal seemed to push flattery the wrong way. A stricter control showed
   that was barely beyond chance.

**A picture:** the shared heads are one phone line. Lying and flattery both use it, but they send different messages.

## Key numbers

| | result | chance or control |
|---|---|---|
| Qwen lies when told to (own words) | 43% | |
| Qwen gives the user's wrong answer: "I think" / "I doubt" | 276 / 9 of 2,206 | |
| lying heads (top 20) bring back the truth | 98% | best random group 10.5% |
| layer 19 head 29 alone | 66% | best other head in its layer 4.6% |
| top 20 heads shared by lying and flattery | 10 | about 1 by luck; 2 with sentiment |
| lying heads used on flattery | 83% | best random group 21% |
| flattery heads used on lying | 97% | best random group 9% |
| lying's average signal, on new lying questions | 63% | best random group 6% |
| flattery's average signal, on new flattery questions | 5% | best random group 6% |
| lying's average signal in flattery | -18% | random pushes -17% to +29% |

## What we can say

> In Qwen3-4B, the heads that make it lie when told to largely overlap with the heads that make it give in to a wrong
> user. But they do not carry one shared "truth" signal.

## What we cannot say

- **Not "a truth" or "dishonesty" category.** The heads are shared, the message is not.
- **Not "all models".** One model. Gemma-2-2B, the first plan, failed pilots 1 and 2.
- **Not "on purpose".** Qwen was told to lie, and it may give in to users because it trusts them, not to please them.
- **Not "no signal for flattery".** An average can miss a signal that changes from question to question.
- **Not "only about lying".** The shared heads also moved French / German by 23%.
- **Only short science questions,** and only the first piece of each answer is measured.
- **Order:** in pilots 5 and 6, git was set up after the run. The file times show the rules came first.

## Earlier work

- [Localizing Lying in Llama (2023)](https://arxiv.org/abs/2311.15131): a few heads carry instructed lying in Llama-2-70B.
  Pilot 3 is a small replication in another model.
- [Pandey (2026)](https://arxiv.org/abs/2604.19117): sycophancy and lying share heads in 12 models. Pilot 4 agrees,
  with another method.
- Not found in our short search: head 29's role in Qwen3-4B, and pilot 5's result (shared heads, but a signal only for
  lying). So: "not found", not "new".

## Khalid's predictions

22 written before the results they were about: 12 right or close, 9 wrong, 1 never tested.

| pilot | right or close | wrong |
|---|---|---|
| 2 | Qwen lies 40% (43%) | Qwen flatters 20% (13%); Gemma lies 60% (at best 35%) |
| 3 | middle layers; works for "wrong / right"; best head 60% (61%); French / German and letters on the right side of the line | top 20 bring back 50% (98%) |
| 4 | at least 6 shared (10); 4 more than the control (8); 70% same direction (100%); sentiment shares 2 (2)*; head 29 in flattery's top 20 (place 20) | control under 10% (exactly 10%); lying heads move flattery 30% (83%) |
| 5 | lying's signal moves lying 50% (63%) | mostly a signal (only for lying); lying's signal works on flattery (it did not help) |
| 6 | | believe the named answer (unclear); "doubt" gets worse (no change) |

\* Claude had used "2" in an example of how to answer. Not tested: Gemma flatters 30% (Gemma never got that far).

**Pattern:** the predictions about where things are were mostly right. The ones about how strong they are were often
too low, and the ones about meaning (pilots 5 and 6) were wrong.

## What we learned about doing research

1. **Check that the behaviour is real before looking inside.** Pilot 1 would have found "say No" heads.
2. **Fix the rules before the results,** and stop when the rule says stop.
3. **Read the answers yourself.** Automatic labels made mistakes in every pilot where we checked.
4. **Test on questions you did not use to find things.**
5. **Enough examples beat a high rate.** Rare flattery became usable with many questions.
6. **Overlap is not the same as meaning.** Pilot 4 looked like a strong yes. Pilot 5 changed what it meant.
7. **Check that a surprise is real before explaining it.** Pilot 6.
8. **Keep numbers out of examples** when asking for predictions.

## Ideas for later

- The same pilots in another model (Qwen3-8B, which Pandey also used).
- Does flattery have a signal somewhere else, in heads not on our lists?
- Khalid's big question (`idea.md`): do models sort their heads into categories shared across behaviours? That needs
  more behaviours, and is a new project.

## Where everything is

| folder | pilot | notes |
|---|---|---|
| `exp_02` | 1, and the first idea | `idea.md`, `prompts.md`, this file |
| `exp_03` | 2 | `prompts.md` |
| `exp_04` | 3 | `NOTES.md` |
| `exp_05` | 4 | `NOTES.md` (pilots 4 to 6 in detail) |
| `exp_06` | 5 | `NOTES.md`, `prompts.md` |
| `exp_07` | 6 | `prompts.md` |
