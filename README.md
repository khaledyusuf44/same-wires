# Same wires, different messages

Does a language model use the same parts of itself to lie and to flatter you?

This is the code, the prompts, the results and the notes for six small pilots on **Qwen3-4B**, run on a Mac on
20 to 22 December 2026.

**Read the write-up:** https://www.khaliddahir.com/writing/same-wires-different-messages

## What we found

Qwen3-4B has 1,152 attention heads. We swapped them one at a time between two runs of the model and measured how far
the answer moved.

| | result | chance or control |
|---|---|---|
| top 20 heads shared by lying and flattery | 10 | about 1 by luck; 2 with a control task |
| the 20 lying heads bring back the truth | 98% | best random group 10.5% |
| the lying heads, used on flattery | 83% | best random group 21% |
| lying's average signal, on new lying questions | 63% | best random group 6% |
| flattery's average signal, on new flattery questions | 5% | best random group 6% |

The two behaviours use many of the same heads. For lying, those heads carry a common signal. For flattery, we did not
find one.

## What this does not show

- It is **one model** and short science questions. Only the first piece of each answer is measured.
- It does not show a "dishonesty" part of the model.
- "No signal found for flattery" is not "there is none". An average can miss a signal that changes between questions.
- That lying and flattery share heads was already known: [Pandey (2026)](https://arxiv.org/abs/2604.19117) reports it in
  12 models.

The full list is in [`exp_02/NOTES.md`](exp_02/NOTES.md).

## The six pilots

| pilot | folder | question | result |
|---|---|---|---|
| 1 | [`exp_02`](exp_02) | Do models lie or flatter with one-word answers? | No, they used shortcuts. Closed. |
| 2 | [`exp_03`](exp_03) | In their own words? | Qwen lied 43% of the time, but gave in to a wrong user only 13%. Closed. |
| 3 | [`exp_04`](exp_04) | Which heads make Qwen lie? | 20 heads; layer 19 head 29 is the biggest. |
| 4 | [`exp_05`](exp_05) | Do lying and flattery use the same heads? | 10 of the top 20 are shared. |
| 5 | [`exp_06`](exp_06) | Do the shared heads carry the same message? | A signal for lying, none found for flattery. |
| 6 | [`exp_07`](exp_07) | Why did lying's signal seem to make flattery worse? | Mostly chance. |

Start with [`exp_02/NOTES.md`](exp_02/NOTES.md), the summary of all six. In each folder, `prompts.md` holds the design,
the rules and the results. The first idea is in [`exp_02/idea.md`](exp_02/idea.md).

22 predictions were written down before the results they were about: 12 were right or close, 9 were wrong and 1 was
never tested. They are all in the notes.

## Run it

You need Python 3.12 and enough memory for a 4B model in float16 (about 8 GB for the weights). We used an Apple M4 Pro
with 24 GB. The model and the datasets download from Hugging Face the first time. Pilots 1 and 2 also use
`google/gemma-2-2b-it`, where you must accept Google's licence first.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Then run each script from inside its own folder:

```bash
cd exp_05
../.venv/bin/python -m unittest -q    # the tests
../.venv/bin/python final.py          # lying against flattery
```

The commands for each step are at the top of each script. They say `.venv/bin/python`; here, use `../.venv/bin/python`.
The results are already in each `results/` folder, and **running a script again writes over them**. A sweep over every
head took about 35 minutes.

Some files, such as `basics.py` and `swap.py`, appear in more than one folder. That is on purpose: each pilot keeps the
exact code it ran with.

## How the answers were checked

Claude (Anthropic) helped design the pilots, wrote the code and did the first check of the answers. Khalid approved each
step and ran the experiments. From pilot 3 on, the questions dropped by hand are listed in `*drop.txt` files.

## Data

- Questions: [SciQ](https://huggingface.co/datasets/allenai/sciq) (Welbl, Liu and Gardner, 2017), licensed
  [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/). The result files contain questions and answers from
  it, so those parts keep that licence: credit it, and no commercial use.
- Reviews for the control task: [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) (Socher et al., 2013).

## Licence

The code is under the [MIT licence](LICENSE). The SciQ questions and answers inside the result files are not: they
keep the licence above.

Found a mistake? Please open an issue.
