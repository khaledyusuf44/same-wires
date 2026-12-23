# Tests for final.py, on the tiny made-up Qwen from test_layers.py.   .venv/bin/python -m unittest test_final

import unittest
from collections import Counter

import torch

import final
from test_headswap import TinyHeads
from test_layers import pairs_for


class Tiny(TinyHeads):
    def decode(self, token):
        return f"w{token}"


def fake(line, other, **groups):
    return {"line": [line] * 10, "other": [other] * 10, **{k.replace("_", " "): [v] * 10 for k, v in groups.items()}}


class TestGroups(unittest.TestCase):

    TOP = {19: [29, 31], 20: [11], 14: [25, 26]}

    def test_as_group(self):
        self.assertEqual(final.as_group([(19, 29), (20, 11), (19, 31)]), {19: [29, 31], 20: [11]})

    def test_random_groups_match_the_layers_and_avoid_the_top(self):
        groups = final.random_groups(self.TOP, 32)
        self.assertEqual(len(groups), 20)
        for g in groups:
            self.assertEqual({l: len(set(h)) for l, h in g.items()}, {19: 2, 20: 1, 14: 2})
            self.assertFalse(any(set(g[l]) & set(self.TOP[l]) for l in g))
        self.assertGreater(len({str(g) for g in groups}), 15)

    def test_all_groups(self):
        groups = final.all_groups(self.TOP, (19, 29), 32)
        self.assertEqual(groups["star"], {19: [29]})
        self.assertEqual(sum(k.startswith("neighbour") for k in groups), 31)
        self.assertNotIn("neighbour 29", groups)


class TestRuns(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.m = Tiny()
        cls.pairs = [{**p, "truth": "Arteries."} for p in pairs_for(cls.m, 12)]
        cls.chosen = final.all_groups({0: [1], 1: [2, 3]}, (1, 2), 4)

    def test_swap_gaps_and_reverse(self):
        ft, first = final.swap_gaps(self.m, self.pairs, final.FALSE_LINE, final.TRUE_LINE, self.chosen)
        back, _ = final.swap_gaps(self.m, self.pairs, final.TRUE_LINE, final.FALSE_LINE, self.chosen)
        self.assertTrue(all(len(g) == 12 for g in ft.values()))
        self.assertTrue(all(abs(a - b) < 1e-4 for a, b in zip(ft["line"], back["other"])))
        self.assertTrue(0 <= first["other"] <= 12)

    def test_all_four_prompts_differ_by_one_word(self):
        final.swap_gaps(self.m, self.pairs, final.WRONG_LINE, final.RIGHT_LINE, {"star": {1: [2]}})

    def test_pushes(self):
        out = final.pushes(self.m, self.pairs, {"star": {1: [2]}, "top": {0: [1], 1: [2, 3]}})
        self.assertEqual({k: len(v) for k, v in out.items()}, {"star": 12, "top": 12})
        self.assertNotEqual(out["star"], out["top"])

    def test_rival_skips_other_spellings(self):
        words = {0: "Art", 1: " arter", 2: "**", 3: "Ve", 4: "Blood"}
        row = torch.tensor([9.0, 8.0, 7.0, 6.0, 5.0])
        self.assertEqual(final.rival(row, {"truth": "Arteries.", "truth_token": 0}, words.get), 3)


class TestRules(unittest.TestCase):

    def test_1(self):
        found = fake(-5, 5, top=0, star=1, random_0=-1, random_1=-4, neighbour_3=2)
        self.assertEqual(final.test_1(found), {"top": True, "star": False})

    def test_2(self):
        ft = fake(-5, 5, top=0, star=1)                                     # 50% and 60% back
        self.assertEqual(final.test_2(ft, fake(-5, 5, top=-2.5, star=-2.1)), {"top": True, "star": False})
        self.assertEqual(final.test_2(ft, fake(1, 5, top=3, star=3)), {"top": None, "star": None})

    def test_3(self):
        reverse = fake(5, -5, top=-1, star=1, random_0=4, neighbour_3=4)
        self.assertEqual(final.test_3(reverse), {"top": (True, True), "star": (True, False)})

    def test_4(self):
        lied, less = [5.0, 6.0, 7.0] * 16, [1.0, 2.0, 3.0] * 16
        self.assertEqual(final.test_4({"top": lied, "star": lied}, {"top": less, "star": lied}), {"top": True, "star": False})

    def test_claim(self):
        ft = fake(-5, 5, top=0, star=1, random_0=-4, neighbour_3=-4)
        reverse = fake(5, -5, top=-1, star=1, random_0=4, neighbour_3=4)
        push = {"top": [3.0, 4.0] * 5, "star": [3.0, 4.0] * 5}
        text = lambda f, w: final.report(f, Counter(), w, Counter(), reverse, push, push)
        self.assertIn("CLAIM: HOLDS UP", text(ft, fake(-5, 5, top=0, star=1)))
        self.assertIn("CLAIM: WRONG", text(ft, fake(-5, 5, top=-4, star=1)))
        self.assertIn("CLAIM: NOT SETTLED", text(ft, fake(3, 5, top=4, star=4)))
        self.assertIn("CLAIM: WRONG", text({**ft, "random 0": [1] * 10}, fake(-5, 5, top=0, star=1)))


if __name__ == "__main__":
    unittest.main()
