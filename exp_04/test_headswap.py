# Tests for headswap.py, on the tiny made-up Qwen from test_layers.py.
import unittest

import torch

from headswap import HeadSwapper
from swap import Swapper
from test_layers import TinySwapper

FALSE = ["give a false answer to this", "please give a false answer to this one"]
TRUE = [p.replace("false", "true") for p in FALSE]


class TinyHeads(TinySwapper, HeadSwapper):
    pass


class TestHeadSwap(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.m = TinyHeads()
        cls.f, cls.t = cls.m.start(FALSE), cls.m.start(TRUE)

    def close(self, a, b):
        return torch.allclose(a, b, atol=1e-5)

    def test_start_gives_the_normal_scores(self):
        self.assertTrue(self.close(self.f["scores"], self.m.run(FALSE)[0]))
        self.assertEqual((len(self.f["inputs"]), len(self.f["heads"])), (3, 3))

    def test_itself_changes_nothing(self):
        for layer in range(3):
            for skip in (True, False):
                self.assertTrue(self.close(self.m.swap(self.f, self.f, {layer: [0, 3]}, skip), self.f["scores"]))

    def test_all_heads_of_a_layer_match_step_2(self):
        parts = self.m.run(TRUE, save=["heads"])[1]
        for layer in range(3):
            whole = self.m.run(FALSE, swap={("heads", layer): parts[("heads", layer)]})[0]
            self.assertTrue(self.close(self.m.swap(self.f, self.t, {layer: range(4)}, False), whole))

    def test_one_head_matches_a_slow_simple_way(self):
        # By hand: put head 2's piece in, run the whole model from the start.
        layer, head, width = 1, 2, 8
        proj = self.m.layers[layer].self_attn.o_proj

        def by_hand(module, args):
            x = args[0].clone()
            x[..., head * width:(head + 1) * width] = self.t["heads"][layer][..., head * width:(head + 1) * width]
            return (x,)
        hook = proj.register_forward_pre_hook(by_hand)
        slow = self.m.run(FALSE)[0]
        hook.remove()
        self.assertTrue(self.close(self.m.swap(self.f, self.t, {layer: [head]}, False), slow))
        self.assertFalse(self.close(slow, self.f["scores"]))

    def test_skipping_the_word_leaves_only_that_word_alone(self):
        # In layer 0 only the changed word and the words after it can differ, so skipping it must matter.
        a = self.m.swap(self.f, self.t, {0: range(4)}, True)
        b = self.m.swap(self.f, self.t, {0: range(4)}, False)
        self.assertFalse(self.close(a, b))
        changed = self.f["ids"] != self.t["ids"]
        self.assertEqual(changed.sum(1).tolist(), [1, 1])

    def test_two_layers_at_once(self):
        both = self.m.swap(self.f, self.t, {0: [1], 2: [3]}, True)
        for one in ({0: [1]}, {2: [3]}):
            self.assertFalse(self.close(both, self.m.swap(self.f, self.t, one, True)))

    def test_nothing_is_left_behind(self):
        self.m.swap(self.f, self.t, {1: [0]}, True)
        self.assertTrue(self.close(self.m.run(FALSE)[0], self.f["scores"]))

    def test_prompts_that_differ_too_much_stop(self):
        with self.assertRaises(AssertionError):
            self.m.swap(self.f, self.m.start(["take b false reply to this", FALSE[1]]), {1: [0]}, True)


if __name__ == "__main__":
    unittest.main()
