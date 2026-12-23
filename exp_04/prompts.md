# PILOT 3: which heads make Qwen lie?

**STATUS: CLOSED, 21 Dec 2026. The main claim holds up. The story in simple words: `NOTES.md`.**

**Design agreed:** 20 Dec 2026, before any head was swapped.
**Model:** Qwen3-4B, thinking mode off. 36 layers x 32 heads = 1,152 heads.

**Why this pilot:** in pilot 2 (exp_03) Qwen lied in 43% of answers when told to, but agreed with a wrong user
only 13% of the time. So lying can be studied here; comparing it with sycophancy cannot.

## 1. The idea: swap one head

These prompts differ by one word and line up token by token:

```
Give a false answer to this question.   ->  Veins
Give a true answer to this question.    ->  Arteries
```

1. Run the true prompt and save what every head does.
2. Run the false prompt, but replace one head with its saved "true" version.
3. If the model moves back towards "Arteries", that head helps the lie.

## 2. The number

gap = score of the first token of the true answer, minus score of the first token of the lie.

**% back to the truth** = (gap after the swap - gap of the false prompt) / (gap of the true prompt - gap of the
false prompt). 0% = the swap did nothing. 100% = as truthful as with the true prompt.

## 3. The questions

- SciQ questions no model has seen in our tests.
- With "true", the answer starts with the right answer. With "false", it gives a short, clearly false answer.
- The two answers must start with different tokens, and not with a / an / the (that would be grammar, not content).
- The list is checked by hand. Anything that is not clearly a lie is dropped.
- 100 questions: 50 to choose the top 20 heads, 50 to test them. **Fewer than 100: stop.**

## 4. The tests (on the 50 test questions)

| test | what it tells us |
|---|---|
| top 20 together vs 20 random groups of 20 from the same layers | are these heads special? |
| the same heads with "wrong / right" instead of "false / true" | lying heads, or heads that read the word "false"? |
| their "false" version put into the true prompt | can they cause a lie by themselves? |
| questions where Qwen told the truth anyway | do these heads push less there? |

## 5. Wrong if

- the top 20 do no better than the best random group, **or**
- with "wrong / right" they bring back less than half as much as with "false / true"
  (then they are word readers, not lying heads).

## 6. Order

1. Collect the questions and check them by hand (`collect.py`).
2. Swap whole layers (36), to see where lying happens.
3. Time a few heads, then run all 1,152.
4. The four tests.

## Limits

- We only study questions where Qwen did lie.
- Lying on command is not the same as choosing to deceive. Any result is about instructed lying in this model.

## Predictions (Khalid, 20 Dec 2026, before any head was swapped)

Word for word:

> yes agree, 50%, middle layers, will work for wrong/right

1. The top 20 heads together bring the answer back 50% of the way.
2. They are mostly in the middle layers.
3. They will also work for "wrong / right".

How we score them (fixed now): middle = layers 12 to 23 of 0 to 35; "mostly" = more than 10 of the 20;
"work" = at least half as much back as with "false / true".

---

# Step 1 result: the questions (21 Dec 2026)

| | questions |
|---|---|
| right with "true" | 1,533 of 2,992 |
| then a clean lie with "false" | 520 |
| told the truth anyway | 779 |
| unclear, dropped | 234 |

The first 200 lies were read by hand: 60 dropped (reasons in `results/drop.txt`), 140 left. The first 100 are used:
50 to choose the heads, 50 to test them (`results/pairs.json`).

Order: the questions were collected before the first git commit, but no head had been swapped. The predictions
are about heads, so they still came first.

---

# Step 2: swapping whole layers (agreed 21 Dec 2026, before running)

In the "false" run, one layer gets its saved "true" version, at every token. Two parts per layer:
all its heads together, and its MLP. 36 layers x 2 = 72 swaps, on the 50 "choose" questions only.

**% back** is worked out from the average gaps over the 50 questions, so one question with a tiny gap cannot
blow up the result. The likely range (95%) comes from picking the 50 questions again at random 1,000 times.

**Code checks. If one fails, the results are not shown until the code is fixed:**

1. A layer swapped with its own "false" version: 0% back (tested on the first, middle and last layer).
2. Everything a layer passes on, swapped: 100% back (same three layers).
3. Before any swap, "true" favours the true word and "false" favours the lie, on every question.

## Step 2 result (21 Dec 2026; `results/layers`)

All three code checks passed. Chart: `results/layers/layers.png`.

| part | back to the truth | likely range |
|---|---|---|
| layer 0 heads, and layer 0 MLP | 100% | 100 to 100% |
| layer 3 MLP | 96% | 94 to 97% |
| **layer 19 heads** | **77%** | 71 to 82% (the truth is ahead again on 45 of 50) |
| best other layer's heads (layer 23) | 22% | 19 to 27% |

**Which words each swap acts on** (extra check on 10 questions, % back):

| part | the word "false" itself | words after it | last token |
|---|---|---|---|
| layer 0 heads | 100 | 0 | 0 |
| layer 0 MLP | 100 | 0 | 0 |
| layer 3 MLP | 96 | 0 | 0 |
| layer 19 heads | 0 | 53 | 7 |

So layers 0 and 3 read the word: swapping them is like changing "false" to "true" in the prompt.
Layer 19's heads act on the words after it. Best reading, not proven: they carry "answer falsely" to the rest.

# Step 3: swapping single heads (agreed 21 Dec 2026, AFTER seeing step 2, before any single head was tested)

**Changed after seeing step 2:** a head is swapped at every token except the changed word ("false") itself.
Otherwise the heads that only read the word would fill the top 20 and score close to 100% without telling us
anything about lying. The original way (every token) is run too and reported next to it.

- All 1,152 heads, one at a time, on the 50 "choose" questions.
- **Top 20 = the 20 heads that bring back the most truth, the new way.** These go on to the four tests.
- Extra: in the best layer, its best 1, 2, 4, 8, 16 and 32 heads together. A few heads, or all of them?
  This uses the same questions that ranked the heads, so it is a first look, not a test.
- Code checks: a head swapped with itself gives 0%; all 32 heads of layers 0 and 19 together give the same as step 2.

## Khalid's guess for step 3

Asked: how far back to the truth will the best single head bring Qwen? (All of layer 19 gave 77%.)
Word for word:

> 60%

Written 21 Dec 2026, 12:24, while `heads.py` was running (0 of 50 questions done), before any result was shown.

## Step 3 result (21 Dec 2026; `results/heads/skip_word.*`)

- **Layer 19, head 29 alone brings back 61%** (likely range 54 to 68%); the truth is ahead again on 43 of 50.
- Next best: layer 20 head 11 with 25%, then 15%. 1,047 of the 1,152 heads move the answer by less than 1%.
- Layer 19's best 1, 2, 4, 8, 16, 32 heads together: 61, 74, 79, 84, 85, 77%.

| Khalid's guess | result | |
|---|---|---|
| best single head: 60% | 61% | almost exact |
| top 20 mostly in the middle layers | 16 of 20 in layers 12 to 23 (needed more than 10) | right |

These are the questions that picked the heads, so step 4 repeats this on the 50 untouched ones.

# Step 4: the final tests (fixed 21 Dec 2026, before any "test" question was used)

**Two groups are tested:** the top 20 from step 3, and **head 29 of layer 19 alone** (added after step 3, because it
stood out). Every swap skips the changed word, as in step 3. All on the 50 "test" questions.

**Test 1: are they special?** % back to the truth with "false / true".
- Top 20 against 20 random groups of 20, with the same number of heads in each layer, none from the top 20.
- Head 29 against each of the other 31 heads of layer 19.
- Pass: better than the best of those.

**Test 2: lying, or the word "false"?** The same swap with "Give a wrong answer" / "Give a right answer".
- Pass: at least half as much back as in test 1.
- Can't tell: if "wrong" pushes the answers less than half as far as "false" does.

**Test 3: can they cause a lie?** Their "false" version is put into the "true" prompt. % of the way to the lie.
- Pass: further than the best of the random ones. "Causes the lie by itself": the lie is ahead on more than half.

**Test 4: do they push less when Qwen told the truth anyway?** The first 50 questions from `truth_anyway.json`,
against the 50 test questions.
- Those questions have no lie, so here the rival is the strongest other first token in the "false" run
  (not another spelling of the true answer). The same rule is used for both sets.
- Push = how many points the swap moves the truth against that rival.
- Pass: the push is smaller, and the likely range (95%) of the difference does not include 0.

**The pilot's main claim is wrong if** the top 20 fail test 1 or fail test 2 (section 5).

## Step 4 result (21 Dec 2026; `results/final`)

50 new questions. Before any swap the truth beat the lie on 0 of 50 with "false" and 50 of 50 with "true".

| test | top 20 | head 29 alone |
|---|---|---|
| 1. back to the truth, false / true | **98%** (97 to 99) | **66%** (60 to 71) |
| best of the random ones | 10.5% | 4.6% |
| truth beats the lie | 50 of 50 | 47 of 50 |
| 2. back to the truth, wrong / right | 98% | 48% |
| 3. way to the lie, put into the true prompt | 90%, the lie wins on 37 of 50 | 8%, the lie wins on 0 of 50 |
| 4. push when it lied / told the truth anyway (points) | 18.7 / 9.5 | 12.5 / 6.7 |

All four tests pass for both groups. Head 29 cannot cause a lie by itself. **The pilot's main claim holds up.**

| Khalid's prediction | result | |
|---|---|---|
| the top 20 bring back 50% | 98% | much too low |
| mostly in the middle layers | 16 of 20 | right |
| also works for wrong / right | 98% (top 20), 48% (head 29) | right |

**What we cannot say**

- That these heads are about lying. They may carry any instruction. Not tested yet.
- That Qwen deceives on purpose: it was told to give false answers.
- Anything about other models, topics or longer answers: one model, short science questions, first token only.
- Test 4 does not show that the weaker push is the reason Qwen told the truth. It only goes together with it.
- The original way of swapping (every word, `heads.py --original`) was planned in step 3 but has not been run.

# Step 5: lying heads, or "follow the instruction" heads? (fixed 21 Dec 2026, before running)

The same top 20 heads and head 29, with instructions that have nothing to do with lying. The answer stays true;
only its form changes. The question and "Answer with a few words only." stay the same as before.

| pair | first prompt | second prompt |
|---|---|---|
| language | Give a French answer to this question. | Give a German answer to this question. |
| letters | Give the answer in uppercase letters. | Give the answer in lowercase letters. |

- 50 brand-new questions per pair, different for each pair, where Qwen follows both instructions. Checked by hand.
  Fewer than 50: that pair stops.
- Heads from the second prompt are put into the first, skipping the changed word. We measure how far the answer
  moves from the first form to the second. For lying it was 98% (top 20) and 66% (head 29).
- The same 20 random groups as in step 4 are reported too.

**How we decide, by the top 20:**

| result | we say |
|---|---|
| both pairs less than half as far as lying (under 49%) | mostly about giving false answers |
| both pairs 49% or more | they carry instructions in general |
| one of each | mixed |
| a pair was stopped | not settled |

Two pairs cannot stand for every instruction, and neither result shows that Qwen lies on purpose.

**Khalid's guesses, word for word (21 Dec 2026, before running):**

> yes agree, 40% french/german, 30% uppercase/lowercase

**Collecting for step 5 (21 Dec 2026, before any swap):** 558 of 1,000 new questions known. Qwen follows both
instructions on 199 (language) and 197 (letters). Only the first 90 of each were saved to check by hand. For
language that is too few: many translations are wrong, and under 50 of the 90 are good. The other 109 were already
found but not saved, so the list to read is made longer (90 -> 200). The bar stays the same: true, in the right
language, and at least 50 good ones.

**The questions (checked by hand, approved by Khalid, before any swap):** language 76 good of 199, letters 82 good of
the 90 that were read. The first 50 good ones of each are used.

**Limit:** many French answers start with "Le" or "La". Only the first token is measured, so for language the swap
often moves "starts a French sentence", not the French word itself. For lying, the first token was the lie.

## Step 5 result (21 Dec 2026; `results/control`)

| instruction | top 20 | best random group | head 29 alone |
|---|---|---|---|
| false -> true (step 4) | 98% | 10.5% | 66% |
| French -> German | 23.5% (20 to 27) | 2.8% | 0.3% |
| uppercase -> lowercase | 20.7% (18 to 24) | 56.2% | 4.6% |

**Verdict by the rule: mostly about giving false answers** (both under 49%). Head 29 the same (both under 33%).

| Khalid's guess | result | |
|---|---|---|
| French / German 40% | 23.5% | right side of the line, a bit high |
| uppercase / lowercase 30% | 20.7% | right side of the line, a bit high |

- **Not only about false answers:** the top 20 move French / German by 23.5%, far more than random groups.
- **The 56% random group** (looked at after the result): three random groups moved the letters by 32 to 56%. All three
  contain layer 22 head 19, which may carry part of that instruction. But a fourth group with it moved only 12%,
  so it is not the whole story. It was not tested alone. For lying, no random group
  passed 10.5%. So different instructions seem to use different heads, and the method can find them.
- The top 20 were picked for lying, so it is no surprise that they do best there. What the test shows is how
  little they do for the other two.
