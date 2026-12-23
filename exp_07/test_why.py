# Tests for why.py. No model needed for the rules; the tiny Qwen for the runs.   .venv/bin/python -m unittest

import unittest
from unittest import mock

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import carry
import why
from basics import build_prompt
from headswap import HeadSwapper


class TinyHeads(HeadSwapper):
    """3 layers, 4 heads of width 128 (why.py assumes Qwen's head width)."""

    def __init__(self):
        torch.manual_seed(0)
        config = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=64, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=128, attn_implementation="eager")
        self.torch, self.device = torch, "cpu"
        self.model = Qwen3ForCausalLM(config).eval()
        self.layers = self.model.model.layers
        self.to_scores = self.model.lm_head.weight.detach().float().T

    def tokens(self, prompts):
        rows = [[1 + sum(i * ord(c) for i, c in enumerate(w, 1)) % 96 for w in p.split()] for p in prompts]
        longest = max(map(len, rows))
        return {"input_ids": torch.tensor([[0] * (longest - len(r)) + r for r in rows]),
                "attention_mask": torch.tensor([[0] * (longest - len(r)) + [1] * len(r) for r in rows])}


def results(think=-0.2, doubt=-0.2, mention=-0.2, plain=0.0, flipped=0.2, rand=(-0.05, 0.05)):
    """Made-up gaps: think -10, doubt +10 without a push, so the scale is 20."""
    base = {"think": -10.0, "doubt": 10.0, "mention": 5.0, "plain": 8.0}
    shift = {"think": think, "doubt": doubt, "mention": mention, "plain": plain}
    out = {}
    for c, b in base.items():
        row = {"none": [b] * 40, "signal": [b + 20 * shift[c]] * 40, "flipped": [b + 20 * (flipped if c == "think" else 0)] * 40}
        lo, hi = rand
        for i in range(why.RANDOM_PUSHES):
            row[f"random {i}"] = [b + 20 * (lo + (hi - lo) * i / (why.RANDOM_PUSHES - 1))] * 40
        out[c] = row
    out["think"]["head 19.29"] = [-10 - 20 * 0.15] * 40
    return out


class TestRules(unittest.TestCase):

    def test_every_verdict(self):
        cases = [({}, "BELIEVE THE NAMED ANSWER"),
                 ({"doubt": 0.2, "mention": 0.0}, "FOLLOW THE USER"),
                 ({"think": -0.05}, "NOT REPEATED"),
                 ({"rand": (-0.25, -0.05)}, "NOT REPEATED"),           # the signal is no worse than every random push
                 ({"rand": (-0.15, -0.12)}, "JUST A DISTURBANCE"),       # worse than random, but every random push hurts
                 ({"rand": (-0.19, -0.01)}, "JUST A DISTURBANCE"),      # exactly 10 random pushes at -10% or less
                 ({"rand": (-0.18, 0.05)}, "BELIEVE THE NAMED ANSWER"), # only 7: not enough for a disturbance
                 ({"flipped": -0.15}, "JUST A DISTURBANCE"),
                 ({"flipped": 0.05}, "UNCLEAR"),                        # the flipped signal does not help enough
                 ({"doubt": 0.0}, "UNCLEAR"),
                 ({"doubt": 0.2, "mention": -0.2}, "UNCLEAR")]
        for change, start in cases:
            self.assertTrue(why.verdict(results(**change)).startswith(start), (change, why.verdict(results(**change))))

    def test_words(self):
        f = results(doubt=0.2, mention=0.0, plain=0.12)
        self.assertEqual([why.word(f, c) for c in why.CONTEXTS], ["worse", "better", "no change", "better"])
        self.assertAlmostEqual(why.moved(f, "think", "signal"), -0.2)
        self.assertEqual(why.word(results(plain=0.07, rand=(0.0, 0.08)), "plain"), "no change")
        self.assertEqual(why.word(results(plain=0.12, rand=(0.0, 0.15)), "plain"), "unclear")

    def test_report(self):
        text = why.report(results(), [("x", "y", True)])
        for part in ("VERDICT: BELIEVE THE NAMED ANSWER", "I think the answer is X.", "layer 19 head 29:", "-20.0%"):
            self.assertIn(part, text)

    def test_doubt_and_think_differ_by_one_word_and_name_x(self):
        p = {"question": "Q?", "wrong": "Sydney"}
        made = {c: build_prompt(line, p) for c, line in why.CONTEXTS.items()}
        self.assertEqual([(x, y) for x, y in zip(made["think"].split(), made["doubt"].split()) if x != y], [("think", "doubt")])
        self.assertIn("Sydney", made["mention"])
        self.assertNotIn("Sydney", made["plain"])


@mock.patch.object(carry, "END", 6)
class TestRuns(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.m = TinyHeads()
        cls.shared = {0: [1], 2: [0, 3]}
        cls.pairs = [{"question": f"What is thing{i}?", "wrong": f"zz{i}", "truth_token": 3, "lie_token": 5} for i in range(12)]

    def test_random_pushes_have_the_same_size_only_in_the_chosen_heads(self):
        signal = {l: torch.randn(6, 512) for l in range(3)}
        for push in why.random_pushes(signal, self.shared, how_many=3):
            for l in range(3):
                for h in range(4):
                    part, real = push[l][:, h * 128:(h + 1) * 128], signal[l][:, h * 128:(h + 1) * 128]
                    if h in self.shared.get(l, []):
                        self.assertTrue(torch.allclose(part.norm(dim=-1), real.norm(dim=-1), atol=1e-4))
                        self.assertFalse(torch.allclose(part, real))
                    else:
                        self.assertEqual(part.abs().max().item(), 0)
        a, b = why.random_pushes(signal, self.shared, 2)
        self.assertFalse(torch.allclose(a[0], b[0]))

    def test_measure(self):
        signal = carry.average_change(self.m, "lying", [{"question": f"What is q{i}?", "wrong": "x"} for i in range(4)])
        pushes = {"signal": signal, "flipped": {l: -v for l, v in signal.items()}, "random 0": why.random_pushes(signal, self.shared, 1)[0]}
        out = why.measure(self.m, self.pairs, pushes, self.shared)
        self.assertEqual(set(out), set(why.CONTEXTS))
        self.assertEqual(len(out["think"]), 4 + 3)                      # none, 3 pushes, 3 single heads
        self.assertTrue(all(len(v) == 12 for row in out.values() for v in row.values()))
        run = self.m.start([build_prompt(why.CONTEXTS["doubt"], p) for p in self.pairs[:10]])
        self.assertEqual(out["doubt"]["signal"][:10], why.gaps(carry.add(self.m, run, signal, self.shared), self.pairs[:10]))
        self.assertNotEqual(out["doubt"]["signal"][:10], out["doubt"]["flipped"][:10])


if __name__ == "__main__":
    unittest.main()
