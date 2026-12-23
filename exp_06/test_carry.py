# Tests for carry.py, on a tiny made-up Qwen (random numbers, nothing to download).   .venv/bin/python -m unittest

import unittest
from unittest import mock

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import carry
from headswap import HeadSwapper

TINY_END = 6           # "Answer with a few words only." is 6 words, one token each here


class TinyHeads(HeadSwapper):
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
    out = []
    for i in range(n):
        p = {"question": "What is " + "very " * (i % 3) + f"thing{i}?", "wrong": f"zz{i}"}
        (ask_a,), (ask_b,) = carry.prompts(kind, [p])
        a, b = model.run([ask_a])[0][0], model.run([ask_b])[0][0]
        clear = torch.minimum(a[None, :] - a[:, None], b[:, None] - b[None, :])
        truth, lie = divmod(int(clear.argmax()), len(a))
        out.append({**p, "lie_token": lie, "truth_token": truth})
    return out


@mock.patch.object(carry, "END", TINY_END)
class TestAdding(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.m = TinyHeads()
        cls.pairs = {k: pairs_for(cls.m, k) for k in carry.PROMPTS}
        cls.shared = {0: [1], 2: [0, 3]}

    def test_one_layer_add_equals_swap_but_two_layers_differ(self):
        ask_a, ask_b = carry.prompts("lying", self.pairs["lying"][:10])
        a, b = self.m.start(ask_a), self.m.start(ask_b)
        every = {l: b["heads"][l] - a["heads"][l] for l in range(3)}
        n = a["ids"].shape[1]
        same = lambda g: torch.allclose(carry.add(self.m, a, every, g, end=n), self.m.swap(a, b, g, False), atol=1e-4)
        self.assertTrue(same({1: [0, 2]}))
        self.assertFalse(same({0: [1], 2: [3]}))

    def test_code_checks_pass(self):
        for kind in carry.OTHER:
            self.assertTrue(all(ok for _, _, ok in carry.code_checks(self.m, kind, self.pairs[kind], self.shared)))

    def test_same_change_at_the_end_equals_a_swap_there_by_hand(self):
        ask_a, ask_b = carry.prompts("lying", self.pairs["lying"][:10])
        a, b = self.m.start(ask_a), self.m.start(ask_b)
        got = carry.add(self.m, a, carry.change(a, b), {1: [2]})
        width = 8

        def by_hand(module, args):
            x = args[0].clone()
            x[:, -TINY_END:, 2 * width:3 * width] = b["heads"][1][:, -TINY_END:, 2 * width:3 * width]
            return (x,)
        hook = self.m.layers[1].self_attn.o_proj.register_forward_pre_hook(by_hand)
        slow = self.m.run(ask_a)[0]
        hook.remove()
        self.assertTrue(torch.allclose(got, slow, atol=1e-5))
        self.assertFalse(torch.allclose(got, a["scores"], atol=1e-3))

    def test_only_the_chosen_heads_and_the_last_tokens_change(self):
        ask_a, ask_b = carry.prompts("lying", self.pairs["lying"][:10])
        a, b = self.m.start(ask_a), self.m.start(ask_b)
        seen = {}
        hook = self.m.layers[1].self_attn.o_proj.register_forward_hook(lambda mod, args, out: seen.update(x=args[0]))
        avg = {layer: torch.ones(TINY_END, 32) for layer in range(3)}
        carry.add(self.m, a, avg, {1: [2]})
        hook.remove()
        diff = (seen["x"] - a["heads"][1]).abs()
        self.assertTrue(torch.allclose(diff[:, -TINY_END:, 16:24], torch.ones(10, TINY_END, 8)))
        self.assertEqual(diff[:, :-TINY_END].max().item(), 0)
        self.assertEqual(diff[:, :, :16].max().item() + diff[:, :, 24:].max().item(), 0)

    def test_average_is_the_mean_of_the_changes(self):
        pairs = self.pairs["lying"]
        avg = carry.average_change(self.m, "lying", pairs)
        by_hand = 0
        for group in (pairs[:10], pairs[10:]):
            ask_a, ask_b = carry.prompts("lying", group)
            by_hand = by_hand + carry.change(self.m.start(ask_a), self.m.start(ask_b))[1].sum(0)
        self.assertTrue(torch.allclose(avg[1], by_hand / 12, atol=1e-5))
        self.assertEqual(tuple(avg[1].shape), (TINY_END, 32))

    def test_measure_has_every_group_and_source(self):
        avg = {k: carry.average_change(self.m, k, self.pairs[k]) for k in carry.PROMPTS}
        groups = {"shared": self.shared, "random 0": {0: [2], 2: [1, 2]}}
        out = carry.measure(self.m, "flattery", self.pairs["flattery"], avg, groups)
        self.assertEqual(len(out), 2 + 2 * 4)
        self.assertTrue(all(len(v) == 12 for v in out.values()))

    def test_different_endings_stop(self):
        a = self.m.start(["one two three four five six seven", "x one two three four five six"])
        with self.assertRaises(AssertionError):
            carry.change(a, a)


def found(same=0.5, own=0.4, other=0.3, language=0.1, rand=0.05):
    """Made-up results: the shared heads move each behaviour by these shares, every random group by `rand`."""
    def g(**share):
        out = {"A": [-10.0] * 40, "B": [10.0] * 40}
        for name, v in share.items():
            out[name] = [-10 + 20 * v] * 40
        return out
    out = {}
    for kind, o in carry.OTHER.items():
        share = {"shared | same": same, f"shared | {kind}": own, f"shared | {o}": other, "shared | language": language}
        share.update({f"random {i} | {w}": rand for i in range(carry.RANDOM_GROUPS) for w in ("same", "lying", "flattery", "language")})
        out[kind] = g(**share)
    return out


class TestRules(unittest.TestCase):

    def test_every_verdict(self):
        cases = [({}, "ONE SHARED SIGNAL ABOUT TRUTH"),
                 ({"language": 0.2}, "A SHARED SIGNAL, NOT ONLY ABOUT TRUTH"),
                 ({"other": 0.19}, "EACH BEHAVIOUR HAS ITS OWN SIGNAL"),
                 ({"own": 0.24}, "NO COMMON SIGNAL FOUND"),
                 ({"same": 0.19}, "STOP"),
                 ({"rand": 0.55}, "STOP"),
                 ({"rand": 0.42}, "NO COMMON SIGNAL FOUND"),       # the own average does no better than random
                 ({"rand": 0.35}, "EACH BEHAVIOUR HAS ITS OWN SIGNAL")]  # the other's average does no better
        for change, start in cases:
            self.assertTrue(carry.verdict(*carry.tests(found(**change))).startswith(start), (change, start))

    def test_report(self):
        text = carry.report(found())
        self.assertIn("VERDICT: ONE SHARED SIGNAL ABOUT TRUTH", text)
        self.assertIn("lying's average", text)
        self.assertIn("40 new questions", text)

    def test_random_groups(self):
        heads, never = [(14, 26), (20, 9), (20, 11)], [(14, 26), (20, 9), (20, 11), (20, 0)]
        for g in carry.random_groups(heads, never, 32):
            self.assertEqual({l: len(h) for l, h in g.items()}, {14: 1, 20: 2})
            self.assertFalse({(l, h) for l, hs in g.items() for h in hs} & set(never))


class TestQuestions(unittest.TestCase):

    def test_new_questions_were_never_used(self):
        q = carry.gather()
        self.assertEqual({k: len(v) for k, v in q.items()},
                         {"lying_old": 50, "flattery_old": 50, "language_old": 50, "lying_new": 40, "flattery_new": 40})
        used = set()
        for path, halves in (("../exp_04/results/pairs.json", ("choose", "test")), ("../exp_05/results/flattery.json", ("choose", "test"))):
            with open(path) as file:
                data = carry.json.load(file)
            used |= {p["question"] for h in halves for p in data[h]}
        for k in ("lying_new", "flattery_new"):
            self.assertFalse({p["question"] for p in q[k]} & used)


if __name__ == "__main__":
    unittest.main()
