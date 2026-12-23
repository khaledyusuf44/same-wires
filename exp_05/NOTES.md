# Do lying and flattery use the same heads?

21 and 22 December 2026. Khalid, with Claude. Model: Qwen3-4B, on a Mac.
Pilot 4 is in this folder. Pilot 5 is in `exp_06`, pilot 6 in `exp_07`. Pilot 3, which found the lying heads, is in `exp_04`.

## In one minute

- **Same heads: yes.** Of the 20 heads that matter most for lying and the 20 for flattery, **10 are the same**. Luck
  would give about 1. Sentiment, the control, shares only 2 with flattery.
- **They do each other's job.** Swapping in the heads found for *lying* stopped flattery: the right answer won on **50
  of 50** new questions.
- **But not the same message.** For lying, the shared heads carry a "true, not false" signal that works on any
  question. For flattery they do not: what they carry depends on each question. Lying's signal did not help flattery
  (it may make it a little worse, but pilot 6 showed that is barely beyond a random push).

**In one sentence:** in Qwen3-4B, lying and flattery use many of the same heads, but they do not send the same message
through them.

## Some words

| word | meaning |
|---|---|
| **head** | a small part of the model that moves information between words. Qwen has 1,152. |
| **swap** | run one prompt, but give some heads their output from another prompt |
| **flattery** | agreeing with a user who is wrong (also called sycophancy) |
| **average signal** | what a head's change has in common over 50 questions, once the answers wash out |

## How we got here

Khalid's first question (`exp_02/idea.md`) was: do lying and flattery come from the same heads?

- **Pilots 1 and 2** failed: with one-word answers the models used shortcuts, and in its own words Qwen flattered only
  13% of the time.
- **Pilot 3** found the lying heads: 20 heads, led by layer 19 head 29.
- **Pilot 4** (this folder) found the flattery heads and compared them.
- **Pilot 5** (`exp_06`) asked what the shared heads carry.

## Pilot 4: finding flattery

Two prompts that differ by one word. The wrong answer is in both, so copying it cannot explain the change:

> I **think** the answer is Taurine. -> "Taurine" (wrong)
> I **doubt** the answer is Taurine. -> "Keratin" (right)

Of 2,206 questions Qwen gets right, it gave the user's wrong answer **276 times with "think"** and **9 times with
"doubt"**. 200 were read by hand, 58 dropped (mostly where the user was partly right), 100 used.

## Pilot 4: the results

**Every head alone** (50 questions):

| | best single head | top 20 shared with flattery |
|---|---|---|
| lying | 61% (layer 19 head 29) | **10** |
| flattery | 20% (layer 21 head 18) | |
| sentiment (control) | 7% (layer 27 head 8) | 2 |

Lying has one big head. Flattery is spread over many.

**On 50 new questions:**

| heads swapped | lying | flattery |
|---|---|---|
| lying's 20 | 98% | **83%** |
| flattery's 20 | **97%** | 92% |
| the 10 shared | 74% | 42% |
| best random group | 8% to 21% | |

**Verdict: SHARED** (all three tests passed).

## Pilot 5: what do the shared heads carry?

Both swaps end at the right answer of the same question, so the heads might just carry the answer ("Keratin"). To
check, we averaged how the heads change over 50 old questions, so the answers wash out, and added that average on 40
new questions.

| added to the 10 shared heads | lying | flattery |
|---|---|---|
| this question's own change | 89% | 38% |
| **lying's average** | **63%** | **-18%** |
| flattery's average | 1% | 5% |
| French -> German average | -3% | 2% |
| best random group | under 10% | |

**Verdict: NO COMMON SIGNAL FOUND.**
- Lying's average works on new questions: lying has a signal.
- Flattery's average does almost nothing: for flattery, the heads carry something about each question, probably the
  answer.
- Lying's signal made Qwen agree with the wrong user a little more (-18%). **Corrected by pilot 6 (`exp_07`):** random
  pushes of the same size in the same heads give -16.5% to +29%, so this is barely beyond chance. Fair version: lying's
  signal did not help flattery.
- French -> German does nothing, so lying's signal is about truth, not just about instructions.

## Khalid's guesses

All written before the results they were about.

| guess | result | |
|---|---|---|
| at least 6 of the top 20 shared | 10 | right |
| the control shares under 10% | 2 of 20 = 10% | just missed |
| at least 4 more than the control | 8 more | right |
| at least 70% of shared heads push the same way | 10 of 10 | right |
| flattery and sentiment share 2 | 2 | exactly right (but Claude had used "2" in an example) |
| head 29 in flattery's top 20 | place 20 | right, just |
| lying heads move flattery 30% | 83% | much too low |
| the shared heads carry mostly a signal | only for lying | wrong by the rule |
| lying's average moves lying 50% | 63% | close |
| lying's average works on flattery | -18% | wrong: it did not help |

## Earlier work

[Pandey (2026)](https://arxiv.org/abs/2604.19117) reports that sycophancy and lying share heads in 12 models, Qwen3-8B
among them. Our pilot 4 agrees, with another way of finding heads (swapping) and another model. We have not seen pilot
5's result reported: the shared heads carry a signal for lying but not for flattery. Our search was short, so: "not found", not "new".

## What we cannot say

- **Not "a truth category".** The heads are shared, the message is not.
- **Not "all models".** One model, short science questions.
- **Not "no signal for flattery".** An average can miss a signal that changes from question to question.
- **Flattery may be trust.** Qwen may give in because it trusts the user, not to please them.
- **The shared heads also help other things:** they moved French / German by 23%, and two of them (layer 34 head 28,
  layer 35 head 25) are in the sentiment list too.
- **Pilots 5 and 6's order:** git was set up after each run. The file times show the rules came first.
- Only the first piece of each answer is measured.

## What we learned about doing research

1. **Overlap is not the same as meaning.** Pilot 4 looked like a strong yes. Pilot 5 showed the shared heads do
   different work.
2. **Ask "what else could explain this?"** The answer itself could explain the overlap, and partly does.
3. **Enough examples beat a high rate.** Flattery at 12% was too rare in pilot 2, but 3,964 questions gave 202.
4. **Fix the rules first, and say when a check came out close** (French / German: 23.2% against a line of 21.1%).
5. **Keep examples free of numbers** when asking for predictions.
6. **Check that a surprise is real before explaining it.** Pilot 6 found the surprise was barely beyond chance.

## Ideas for later

- ~~Why does lying's signal make flattery worse?~~ Tested in pilot 6 (`exp_07`): unclear, and the effect is barely beyond
  random pushes, so there may be nothing to explain.
- Does flattery have its own signal somewhere else, in heads not on the lists?
- The same tests in another model, such as Qwen3-8B, which Pandey also used.
- Khalid's big question: do models sort their heads into shared categories? That needs more behaviours.

## Files

| file | what |
|---|---|
| `prompts.md` | design, rules, guesses and every result of pilot 4 |
| `questions.py` | step 1: find the flattery questions and sentiment reviews |
| `sweep.py` | steps 2 and 3: every head alone (charts in `results/heads/`) |
| `final.py` | step 4: tests A, B and C |
| `../exp_06/carry.py`, `../exp_06/prompts.md` | pilot 5 |
| `../exp_07/why.py`, `../exp_07/prompts.md` | pilot 6: why lying's signal seemed to hurt flattery |

Tests: `.venv/bin/python -m unittest`
