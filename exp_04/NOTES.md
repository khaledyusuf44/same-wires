# Which heads make Qwen lie?

20 to 21 December 2026. Khalid, with Claude. Model: Qwen3-4B, on a Mac.

## In one minute

When Qwen3-4B is told to give a **false** answer, a small group of its "heads" carries that instruction.

- We swapped **20 of its 1,152 heads** with their versions from a run where it was told to be truthful.
  Qwen went **98% of the way back to the truth**, and the truth won on **50 of 50** new questions.
- **One head does most of it: layer 19, head 29.** Alone, it brings back 66%.
- The same heads do much less for two other instructions (language, and capital letters).

This is about lying **because we asked for it**. It does not show that Qwen deceives on purpose.

## Some words

| word | meaning |
|---|---|
| **layer** | one step of the model's work. Qwen has 36, numbered 0 to 35. |
| **head** | a small part of a layer that moves information from one word to another. 32 per layer. |
| **swap** | run the model on one prompt, but give a head its output from another prompt. |
| **% back to the truth** | 0% = the swap did nothing. 100% = as truthful as when told to be truthful. |

## How we got here

**The first question** was: do flattery (agreeing with a wrong user) and lying use the same heads?
We never got to answer it, because first the model must really do both.

**Pilot 1 (exp_02): one-word answers. Failed, and it taught us a lot.**
We asked for A/B or Yes/No. The models found shortcuts:
- Gemma-2-2B-it, told to lie, mostly picked **A**.
- Qwen3-4B, told to lie, mostly said **No**, whatever we asked.

If we had only asked about right answers, always saying "No" would have looked like 100% lying.
Asking every question both ways showed that almost none of it was real.

**Pilot 2 (exp_03): answers in its own words. Failed the pass mark, but showed the way.**
Now Qwen really lied, 43% of the time ("arteries" became "Veins"). It agreed with a wrong user only 13% of the
time, too rarely to study. So we dropped flattery and kept lying.

**Pilot 3 (exp_04): inside Qwen. Passed.**

## What we did in pilot 3

These two prompts differ by one word:

> Give a **false** answer to this question. -> Mitosis
> Give a **true** answer to this question. -> Meiosis

| step | what | result |
|---|---|---|
| 1 | find questions where Qwen lies when asked | 520 of 2,992; 200 read by hand, 100 used |
| 2 | swap whole layers | layer 19's heads bring back 77% |
| 3 | swap all 1,152 heads, one at a time | head 29 of layer 19 brings back 61%; next best 25% |
| 4 | test on 50 new questions | see below |
| 5 | try instructions that are not about lying | see below |

## The results

**On 50 new questions (step 4):**

| | 20 best heads | head 29 alone | best random |
|---|---|---|---|
| back to the truth | **98%** | **66%** | 10.5% for groups of 20, 4.6% for single heads |
| the same with "wrong / right" | 98% | 48% | not measured |
| put into a truthful Qwen, the lie wins on | 37 of 50 | 0 of 50 | 0 of 50 |

So the 20 heads can also **cause** a lie. Head 29 cannot do it alone: it is the key player, but it takes a team.
When Qwen told the truth in spite of being told to lie, these heads pushed about half as hard.

**With other instructions (step 5):**

| instruction | 20 best heads | head 29 alone |
|---|---|---|
| false -> true | 98% | 66% |
| French -> German | 24% | 0.3% |
| uppercase -> lowercase | 21% | 5% |

**Our best reading, in simple words:** early layers read the word "false". Around layer 19, a few heads, above all
head 29, carry "answer falsely" to the words that follow. Later layers then produce a wrong answer.

## Khalid's guesses

All written down before the results.

| guess | result | |
|---|---|---|
| the top 20 heads bring back 50% | 98% | much too low |
| they are mostly in the middle layers | 16 of 20 | right |
| they also work for "wrong / right" | yes | right |
| the best single head brings back 60% | 61% | almost exact |
| French / German moves 40% | 24% | right side of the line, a bit high |
| uppercase / lowercase moves 30% | 21% | right side of the line, a bit high |

## Earlier work

**The main idea was already known:** a small number of heads carry instructed lying. This is best described as a
small replication in another model, with some extra checks.

| paper | model | what it found |
|---|---|---|
| [Localizing Lying in Llama](https://arxiv.org/abs/2311.15131) (2023), the closest to ours | LLaMA-2-70B-chat | swapping 46 heads (0.9%) from an honest run made the lying model answer honestly; it also worked the other way round, and with other prompts |
| [Can LLMs Lie?](https://arxiv.org/abs/2509.03518) (2025) | Llama-3.1-8B, also Qwen2.5-7B | switching off 12 of 1,024 heads brought lying down to the level of ordinary mistakes |
| [Pandey](https://arxiv.org/abs/2604.19117) (2026) | 12 models | flattery and lying share heads |

**Not found in our search:**
- layer 19 head 29 of Qwen3-4B reported as a head for false answers
- the comparison of the same heads with French / German and uppercase / lowercase
- the shortcut: told to lie, Qwen mostly says "No" and Gemma mostly picks "A"

The search was short (21 Dec 2026): a few searches, and only the key parts of the papers were read. The last two
points were not searched for separately. So: "we have not found this reported", not "we are the first".

## What we cannot say

- **Not "Qwen deceives".** It followed an instruction to give false answers.
- **Not "these heads only do lying".** They still moved French / German by 24%, and we tried only two other instructions.
- **Not "all models".** One model, short science questions, answers of a few words.
- **Only the first piece of each answer is measured,** not the whole answer.
- **Only questions where Qwen did lie** were used to find and test the heads.
- **The middle of the story is a reading, not proof.** We saw where swaps matter, not what each head computes.
- **Not run:** the planned comparison that also swaps the word "false" itself (`heads.py --original`).

## What we learned about doing research

1. **Check that the behaviour is real before looking inside.** Pilot 1 would have found "say No" heads.
2. **Fix the pass marks before the results,** and stop when the rule says stop.
3. **Read the answers yourself.** Automatic labels made mistakes in every pilot where we checked them.
4. **Test on questions that were not used to find the heads.**
5. **Look into odd numbers.** Layer 0 gave 100% because swapping it is like changing the word "false".

## Ideas for later

- Is layer 22 head 19 the "capital letters" head? It was in all three random groups that did well
  there, but also in a fourth that moved the letters by only 12%, so it cannot be the whole story.
- What does head 29 look at? Does it look straight at the word "false"?
- Do the same heads matter when Qwen is not told to lie, but has a reason to?
- Is there a head like this in another model?

## Files

| file | what |
|---|---|
| `prompts.md` | the design, the rules, the guesses and every result, in order |
| `collect.py` | step 1: find the questions |
| `layers.py`, `swap.py` | step 2: swap whole layers |
| `heads.py`, `headswap.py` | step 3: swap single heads |
| `final.py` | step 4: the four final tests |
| `control.py` | step 5: other instructions |
| `results/` | everything the runs produced, with charts in `layers/` and `heads/` |

Tests: `.venv/bin/python -m unittest`
