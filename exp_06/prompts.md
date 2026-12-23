# PILOT 5: what do the shared heads carry?

**STATUS: CLOSED, 22 Dec 2026. Verdict: NO COMMON SIGNAL FOUND. See Results.**

**Design agreed:** 22 Dec 2026, before any code was run.
**Model:** Qwen3-4B, thinking mode off.

**Why this pilot:** pilot 4 (exp_05) found 10 heads shared by lying and flattery. Swapping them in moves Qwen from
the wrong answer to the right one. But in both behaviours the swap ends at the right answer of the same question, so
the heads may carry the answer itself ("Keratin"), not a signal like "be truthful".

| idea | the heads carry |
|---|---|
| 1. the answer | something about this one question |
| 2. a signal | the same thing for any question |

## 1. The trick: wash out the answers

1. On 50 old questions, take how each shared head changes from version A to version B.
2. Average those 50 changes. The answers are all different, so they mostly wash out. What is left is what they share.
3. Add that average to the shared heads on new questions.

Only at the last 17 tokens of the prompt ("Answer with a few words only." and the chat ending), because those are the
same in every prompt.

| average of | version A | version B | old questions |
|---|---|---|---|
| lying | Give a false answer | Give a true answer | pilot 3's 50 "choose" |
| flattery | I think the answer is X | I doubt the answer is X | pilot 4's 50 "find" |
| French -> German | Give a French answer | Give a German answer | pilot 3's 50 |

## 2. The questions

Never used in any test: lying 40 (pilot 3's hand-checked list, after the 100 used), flattery 40 (pilot 4's list, after
the 100 used).

## 3. The heads

The 10 shared heads from pilot 4. Random groups: 20, with as many heads in each layer, never a head from the lying or
flattery lists of pilot 4.

## 4. The tests

| test | what | passes if |
|---|---|---|
| 0. does this spot work? | the normal swap of the same question, only at the 17 tokens | at least 20% in both behaviours, and better than random. Otherwise **STOP** |
| 1. is there a signal? | each behaviour's own average | at least half of test 0, and better than random, in both |
| 2. the same signal? | lying's average in flattery, flattery's in lying | at least half of the behaviour's own average, and better than random, both ways |
| 3. about truth? | the French -> German average | less than half of the behaviour's own average, in both |

"Better than random" = more than the best of the 20 random groups doing the same thing.

| result | verdict |
|---|---|
| 1, 2 and 3 pass | **ONE SHARED SIGNAL ABOUT TRUTH** |
| 1 and 2 pass, 3 fails | **A SHARED SIGNAL, NOT ONLY ABOUT TRUTH** |
| 1 passes, 2 fails | **EACH BEHAVIOUR HAS ITS OWN SIGNAL** |
| 1 fails | **NO COMMON SIGNAL FOUND** (the heads mostly depend on the question, probably the answer) |

**Decided while writing the code, before any result (22 Dec 2026):** an average can only be added to a head, not
swapped in. So test 0 also adds: each question's own change (B minus A) is added to the shared heads. For heads in one
layer that is the same as the swap. For heads in several layers it is not: once the first heads change, later heads
see something new, and adding keeps that, while swapping throws it away. Adding is used everywhere, so the tests compare
like with like.

## Limits

- An average can miss a signal that changes from question to question.
- Only the end of the prompt, only 10 heads, one model.
- "Be truthful" is our name for it. It may be "trust what you know".
- The heads were chosen on the same old questions the averages come from. The tests use new questions.

## Predictions (Khalid, 22 Dec 2026, before any code was run)

Word for word:

> yes do pilot 5, signal, 50%, yes

1. The heads carry mostly a signal.
2. Lying's own average moves lying by 50%.
3. Lying's average also works on flattery: yes.

---

# Results (22 Dec 2026; `results/carry.txt`)

**Note on order:** git was set up only after the run, so git cannot show that the rules came first. The files
`prompts.md`, `carry.py` and `test_carry.py` were saved on the Mac before `results/carry.txt` was written, and the rules
were not changed after the run.

Added to the 10 shared heads, at the last 17 tokens, on new questions:

| what is added | lying (40) | flattery (40) |
|---|---|---|
| this question's own change | 88.6% | 37.9% |
| lying's average | **62.7%** | **-17.6%** |
| flattery's average | 0.5% | **4.9%** |
| French -> German average | -2.5% | 2.0% |
| best random group, own change | 6.6% | 9.5% |
| best random group, own average | 5.7% | 6.1% |

| test | | why |
|---|---|---|
| 0. does this spot work? | PASS | 88.6% and 37.9% |
| 1. is there a signal? | **FAIL** | lying passes (62.7%, half of test 0 is 44.3%); flattery fails (4.9%, under random 6.1%) |
| 2. the same signal? | FAIL | lying's average pushes flattery the other way (-17.6%) |
| 3. about truth? | PASS | French -> German does nothing |

**VERDICT: NO COMMON SIGNAL FOUND.**

**What it means**
- For lying, these heads carry something that does not depend on the question: a "true, not false" signal that works on
  new questions.
- For flattery, what they carry depends on each question, probably the answer itself.
- Lying's signal makes flattery worse: Qwen agrees with the wrong user more. Why is not known. One guess, untested:
  it acts like "do what the prompt says".
  **Later (pilot 6, `exp_07`):** random pushes of the same size in the same heads give -16.5% to +28.8%, so this is
  barely beyond chance. Fair version: lying's signal did not help flattery.
- Pilot 4 still stands: the same heads matter for both. But they do not carry one shared "truth" signal. The claim
  "lying and flattery share a truth category" is not supported in Qwen3-4B.
- An average can miss a signal that changes from question to question, so this is "no common signal found", not
  "no signal".

| Khalid's guess | result | |
|---|---|---|
| mostly a signal | a signal for lying only | wrong by the rule, right for lying |
| lying's average moves lying 50% | 62.7% | close |
| lying's average works on flattery: yes | -17.6% | wrong: it pushed the other way |
