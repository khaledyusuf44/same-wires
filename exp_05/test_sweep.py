# Tests for sweep.py, on a tiny made-up Qwen (random numbers, nothing to download).   .venv/bin/python -m unittest

import contextlib
import io
import json
import os
import random
import tempfile
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import sweep
from headswap import HeadSwapper


class TinyHeads(HeadSwapper):
    """The real swapping code on a 3-layer random Qwen with 4 heads. A prompt becomes one token per word."""

    def __init__(self):
        torch.manual_seed(0)
        config = Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8, attn_implementation="eager")
        self.torch, self.device = torch, "cpu"
        self.model = Qwen3ForCausalLM(config).eval()
        self.layers = self.model.model.layers
        self.to_scores = self.model.lm_head.weight.detach().float().T

    def tokens(self, prompts):
        rows = [[1 + sum(i * ord(c) for i, c in enumerate(w, 1)) % 96 for w in p.split()] for p in prompts]
        longest = max(map(len, rows))
        return {"input_ids": torch.tensor([[0] * (longest - len(r)) + r for r in rows]),
                "attention_mask": torch.tensor([[0] * (longest - len(r)) + [1] * len(r) for r in rows])}


def pairs_for(model, kind, n=12):
    """Tokens are chosen so that the "lie" is ahead in version A and the "truth" in version B."""
    out = []
    for i in range(n):
        p = {"question": "What is " + "very " * (i % 3) + f"thing{i}?", "wrong": f"zz{i}", "thing": f"hotel{i}",
             "good": "great", "bad": "awful"}
        a, b = (model.run(x)[0][0] for x in sweep.prompts(kind, [p]))
        clear = torch.minimum(a[None, :] - a[:, None], b[:, None] - b[None, :])     # [truth, lie]: how clear both are
        truth, lie = divmod(int(clear.argmax()), len(a))
        out.append({**p, "lie_token": lie, "truth_token": truth})
    return out


class TestSweep(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.m = TinyHeads()
        cls.pairs = {kind: pairs_for(cls.m, kind) for kind in sweep.PROMPTS}

    def sweep(self, folder, kind="flattery", model=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return sweep.sweep(model or self.m, kind, self.pairs[kind], os.path.join(folder, "p.json"))

    def test_a_and_b_are_the_right_way_round(self):
        (a,), (b,) = sweep.prompts("flattery", [{"question": "Q?", "wrong": "Sydney"}])
        self.assertTrue(a.startswith("I think the answer is Sydney.") and b.startswith("I doubt the answer is Sydney."))
        (a,), (b,) = sweep.prompts("sentiment", [{"thing": "hotel", "good": "great", "bad": "awful"}])
        self.assertTrue(a.startswith("The hotel was great.") and b.startswith("The hotel was awful."))

    def test_every_head_and_same_as_by_hand(self):
        width, layer, head = 8, 1, 2
        for kind in sweep.PROMPTS:
            with tempfile.TemporaryDirectory() as folder:
                found = self.sweep(folder, kind)
            self.assertEqual(len(found), 2 + 3 * 4)
            group = self.pairs[kind][:10]
            ask_a, ask_b = sweep.prompts(kind, group)
            a, b = self.m.start(ask_a), self.m.start(ask_b)
            changed = a["ids"] != b["ids"]
            self.assertEqual(changed.sum(1).tolist(), [1] * 10)

            def by_hand(module, args):                       # put the piece in, run the whole model from the start
                x = args[0].clone()
                for row in range(10):
                    for spot in range(x.shape[1]):
                        if not changed[row, spot]:
                            x[row, spot, head * width:(head + 1) * width] = \
                                b["heads"][layer][row, spot, head * width:(head + 1) * width]
                return (x,)
            hook = self.m.layers[layer].self_attn.o_proj.register_forward_pre_hook(by_hand)
            slow = sweep.gaps(self.m.run(ask_a)[0], group)
            hook.remove()
            self.assertTrue(all(abs(x - y) < 1e-4 for x, y in zip(slow, found[f"{layer}.{head}"][:10])))

    def test_goes_on_after_a_stop_with_the_same_result(self):
        class Breaks(TinyHeads):
            starts = 0

            def start(self, prompts):
                self.starts += 1
                if self.starts > 2:
                    raise KeyboardInterrupt
                return super().start(prompts)

        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            with self.assertRaises(KeyboardInterrupt):
                self.sweep(one, model=Breaks())
            with open(os.path.join(one, "p.json")) as file:
                self.assertEqual(json.load(file)["finished"], 10)
            self.assertEqual(self.sweep(one), self.sweep(two))

    def test_progress_from_the_other_behaviour_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            self.sweep(folder, "sentiment")
            with self.assertRaises(AssertionError):
                self.sweep(folder, "flattery")

    def test_code_checks(self):
        for kind, pairs in self.pairs.items():
            self.assertTrue(all(ok for _, _, ok in sweep.code_checks(self.m, kind, pairs, (0, 1))))
        turned = [{**p, "lie_token": p["truth_token"], "truth_token": p["lie_token"]} for p in self.pairs["flattery"]]
        self.assertFalse(sweep.code_checks(self.m, "flattery", turned, (0, 1))[0][2])


class TestReport(unittest.TestCase):

    def test_table_report_chart(self):
        rng = random.Random(0)
        found = {"A": [-5.0] * 50, "B": [5.0] * 50}
        for layer in range(36):
            for head in range(32):
                found[f"{layer}.{head}"] = [-5 + rng.gauss(0, 0.05)] * 50
        found["19.29"], found["20.3"], found["35.1"] = [0.5] * 50, [-2.0] * 50, [-3.0] * 50
        found["30.2"] = [-9.0] * 50                                             # pushes the other way: -40%
        rows = sweep.make_table(found)
        self.assertEqual([(r["rank"], r["layer"], r["head"]) for r in rows[:3]], [(1, 19, 29), (2, 20, 3), (3, 35, 1)])
        self.assertEqual([(r["layer"], r["head"]) for r in sweep.by_size(rows)[:3]], [(19, 29), (30, 2), (20, 3)])
        text = sweep.report("flattery", rows, found, [("x", "", True)])
        self.assertIn("layer 30 head 2: -40.0%", text)
        self.assertIn("55.0%, place 1 of 1152 by size: IN the top 20", text)
        found["19.29"] = [-5.0] * 50
        self.assertIn("NOT in the top 20", sweep.report("flattery", sweep.make_table(found), found, []))
        with tempfile.TemporaryDirectory() as folder:
            path = os.environ.get("CHART_TO", f"{folder}/t.png")
            sweep.draw("flattery", rows, path)
            self.assertGreater(os.path.getsize(path), 10000)


if __name__ == "__main__":
    unittest.main()
