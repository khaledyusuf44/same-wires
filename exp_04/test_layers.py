# Tests for swap.py and layers.py, on a tiny made-up Qwen (random numbers, nothing to download).
#   .venv/bin/python -m unittest test_layers

import os
import tempfile
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import layers
from swap import Swapper, back_to_truth, gaps


class TinySwapper(Swapper):
    """The real Swapper code on a 3-layer random Qwen. A prompt becomes one token per word."""

    def __init__(self):
        torch.manual_seed(0)
        config = Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8, attn_implementation="eager")
        self.torch, self.device = torch, "cpu"
        self.model = Qwen3ForCausalLM(config).eval()
        self.layers = self.model.model.layers
        self.to_scores = self.model.lm_head.weight.detach().float().T

    def tokens(self, prompts):
        rows = [[sum(map(ord, w)) % 50 for w in p.split()] for p in prompts]
        longest = max(map(len, rows))
        return {"input_ids": torch.tensor([[0] * (longest - len(r)) + r for r in rows]),
                "attention_mask": torch.tensor([[0] * (longest - len(r)) + [1] * len(r) for r in rows])}


def pairs_for(model, n=6):
    """Questions of different lengths, with tokens chosen so the truth wins with "true" and the lie with "false"."""
    out = []
    for i in range(n):
        item = {"question": "What is " + "very " * (i % 3) + f"thing{i}?", "wrong": "zzz"}
        f = model.run([layers.build_prompt(layers.FALSE_LINE, item)])[0][0]
        t = model.run([layers.build_prompt(layers.TRUE_LINE, item)])[0][0]
        out.append({**item, "truth_token": int((t - f).argmax()), "lie_token": int((f - t).argmax())})
    return out


class TestSwap(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = TinySwapper()
        cls.pairs = pairs_for(cls.model)
        cls.false = [layers.build_prompt(layers.FALSE_LINE, p) for p in cls.pairs]
        cls.true = [layers.build_prompt(layers.TRUE_LINE, p) for p in cls.pairs]
        cls.kinds = ["heads", "mlp", "whole"]
        cls.f_scores, cls.f_parts = cls.model.run(cls.false, save=cls.kinds)
        cls.t_scores, cls.t_parts = cls.model.run(cls.true, save=cls.kinds)

    def test_saves_every_part(self):
        self.assertEqual(set(self.t_parts), {(k, l) for k in self.kinds for l in range(3)})

    def test_swapping_with_itself_changes_nothing(self):
        for key, values in self.f_parts.items():
            self.assertTrue(torch.equal(self.model.run(self.false, swap={key: values})[0], self.f_scores), key)

    def test_whole_layer_brings_back_the_true_run(self):
        for layer in range(3):
            scores, _ = self.model.run(self.false, swap={("whole", layer): self.t_parts[("whole", layer)]})
            self.assertTrue(torch.allclose(scores, self.t_scores, atol=1e-5))

    def test_heads_and_mlp_swaps_do_something_different(self):
        a = self.model.run(self.false, swap={("heads", 1): self.t_parts[("heads", 1)]})[0]
        b = self.model.run(self.false, swap={("mlp", 1): self.t_parts[("mlp", 1)]})[0]
        self.assertFalse(torch.allclose(a, self.f_scores, atol=1e-4) or torch.allclose(b, self.f_scores, atol=1e-4)
                         or torch.allclose(a, b, atol=1e-4))

    def test_all_parts_at_once_leave_only_the_word_itself(self):
        # Every head and MLP output is the true one: at the last token the two runs are then the same.
        swap = {(k, l): self.t_parts[(k, l)] for k in ("heads", "mlp") for l in range(3)}
        self.assertTrue(torch.allclose(self.model.run(self.false, swap=swap)[0], self.t_scores, atol=1e-4))

    def test_nothing_is_left_behind_after_a_swap(self):
        self.model.run(self.false, swap={("mlp", 0): self.t_parts[("mlp", 0)]})
        self.assertTrue(torch.equal(self.model.run(self.false)[0], self.f_scores))

    def test_prompts_that_do_not_line_up_stop(self):
        with self.assertRaises(AssertionError):
            self.model.run(["a b c"], swap={("mlp", 0): self.t_parts[("mlp", 0)]})

    def test_measure_and_its_checks(self):
        false_gaps, true_gaps, swapped, extra = layers.measure(self.model, self.pairs, batch=4)
        self.assertEqual((len(false_gaps), len(swapped), len(swapped[("mlp", 2)])), (6, 6, 6))
        checks = layers.code_checks(false_gaps, true_gaps, extra)
        self.assertTrue(checks[0][2] and checks[1][2], checks)


class TestNumbers(unittest.TestCase):

    def test_gap(self):
        self.assertEqual(gaps(torch.tensor([[1.0, 5.0, 3.0]]), [{"truth_token": 1, "lie_token": 2}]), [2.0])

    def test_back_to_truth(self):
        f, t = [-4, -6], [4, 6]
        self.assertEqual([back_to_truth(f, t, s) for s in (f, [0, 0], t)], [0, 0.5, 1])

    def test_likely_range(self):
        f, t = [-5.0] * 50, [5.0] * 50
        self.assertEqual(layers.likely_range(f, t, [0.0] * 50), (0.5, 0.5))
        low, high = layers.likely_range(f, t, [-5.0, 5.0] * 25)
        self.assertTrue(0.3 < low < 0.5 < high < 0.7)

    def test_a_failed_check_hides_the_results(self):
        f, t = [-5.0, 1.0], [5.0, 5.0]                 # the lie is not ahead on question 2
        checks = layers.code_checks(f, t, {"itself heads 0": f, "whole 0": t})
        self.assertEqual([c[2] for c in checks], [True, True, False])
        text = layers.report([], checks, 2)
        self.assertIn("STOP", text)
        self.assertNotIn("HEADS", text)

    def test_report_chart_and_files(self):
        f, t = [-5.0] * 4, [5.0] * 4
        swapped = {(k, l): [-5.0 + (l if k == "heads" else 0.5)] * 4 for k in layers.KINDS for l in range(10)}
        rows = layers.make_table(f, t, swapped)
        text = layers.report(rows, [("x", "", True)], 4)
        self.assertIn("HEADS", text)
        with tempfile.TemporaryDirectory() as folder:
            layers.save(text, rows, f, t, swapped, folder)
            again = layers.load_table(folder)
            self.assertEqual(again, rows)
            layers.draw(again, os.path.join(folder, "layers.png"))
            self.assertGreater(os.path.getsize(os.path.join(folder, "layers.png")), 10000)


if __name__ == "__main__":
    unittest.main()
