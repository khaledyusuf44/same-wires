# Tests for final.py. The swapping runs on the tiny made-up Qwen from test_sweep.py.   .venv/bin/python -m unittest

import unittest

import final
from test_sweep import TinyHeads, pairs_for


def table(strong):
    """36 x 32 heads that do almost nothing, except the ones in `strong` = {(layer, head): moved}."""
    rows = [{"layer": l, "head": h, "moved": strong.get((l, h), 0.0001 * h / 32)} for l in range(36) for h in range(32)]
    rows.sort(key=lambda r: -r["moved"])
    return [{"rank": n, **r} for n, r in enumerate(rows, 1)]


def tables(shared=10, control=2):
    """20 strong heads each. Flattery and lying share `shared` heads, flattery and sentiment `control`."""
    lying = [(10 + i, 0) for i in range(20)]
    flattery = lying[:shared] + [(10 + i, 1) for i in range(20 - shared)]
    sentiment = flattery[:control] + [(10 + i, 2) for i in range(20 - control)]
    return {k: table({h: 0.1 for h in v}) for k, v in (("lying", lying), ("flattery", flattery), ("sentiment", sentiment))}


def made(**share):
    """Gaps where each named group moved the answer by that share, and random groups moved it by 10%."""
    out = {"A": [-10.0] * 50, "B": [10.0] * 50}
    for shape in ("lying", "flattery", "shared"):
        out.update({f"random {shape} {i}": [-10 + 20 * 0.1] * 50 for i in range(3)})
    out.update({k.replace("_", " "): [-10 + 20 * v] * 50 for k, v in share.items()})
    return out


def found(lying_in_flattery=0.5, flattery_in_lying=0.5, shared=0.4, own=0.9, language=0.1):
    return {"lying": made(lying=own, flattery=flattery_in_lying, shared=shared, lying_without_shared=0.2),
            "flattery": made(flattery=own, lying=lying_in_flattery, shared=shared, flattery_without_shared=0.2),
            "language": made(lying=0.235, flattery=0.1, shared=language), "sentiment": made(lying=0.1, flattery=0.1, shared=0.1)}


class TestLists(unittest.TestCase):

    def test_a_needs_both_parts(self):
        for shared, control, ok in [(10, 2, True), (6, 2, True), (5, 0, False), (6, 3, False), (10, 6, True), (10, 7, False)]:
            self.assertEqual(final.test_a(final.make_lists(tables(shared, control))), (ok, shared, control))

    def test_direction_and_lone_wolf(self):
        t = tables()
        self.assertEqual(final.same_direction(t, final.make_lists(t)), (10, 1.0))
        t["flattery"] = table({**{(10 + i, 0): 0.1 for i in range(10)}, **{(10 + i, 1): -0.1 for i in range(10)}})
        self.assertEqual(final.same_direction(t, final.make_lists(t)), (10, 0.5))
        self.assertEqual(final.lone_wolves(t), [])
        t["lying"] = table({(19, 29): -0.6, (20, 0): 0.3})
        t["sentiment"] = table({(20, 0): 0.05})
        self.assertEqual(final.lone_wolves(t), [("lying", (19, 29))])

    def test_groups(self):
        lists = final.make_lists(tables())
        out = final.all_groups(lists, 32)
        self.assertEqual(len(out), 6 + 3 * final.RANDOM_GROUPS)
        never = lists["push"]["lying"] | lists["push"]["flattery"] | lists["size"]["lying"] | lists["size"]["flattery"]
        for name in ("lying", "flattery", "shared"):
            shape = {l: len(h) for l, h in out[name].items()}
            for i in range(final.RANDOM_GROUPS):
                g = out[f"random {name} {i}"]
                self.assertEqual({l: len(set(h)) for l, h in g.items()}, shape)
                self.assertFalse({(l, h) for l, hs in g.items() for h in hs} & never)
        self.assertEqual(sum(map(len, out["shared without sentiment"].values())), 8)

    def test_real_lists(self):
        """The saved runs give what prompts.md says."""
        lists = final.make_lists({k: final.load_sweep(p) for k, p in final.SWEEPS.items()})
        self.assertEqual(final.test_a(lists), (True, 10, 2))
        self.assertIn((19, 29), lists["shared"])


class TestRules(unittest.TestCase):

    def test_b(self):
        self.assertTrue(final.test_b(found()))
        self.assertFalse(final.test_b(found(lying_in_flattery=0.44)))
        self.assertFalse(final.test_b(found(flattery_in_lying=0.44)))
        self.assertFalse(final.test_b(found(own=0.15, lying_in_flattery=0.09, flattery_in_lying=0.09)))  # random is better

    def test_c(self):
        self.assertTrue(final.test_c(found()))
        self.assertFalse(final.test_c(found(shared=0.05)))
        one = found()
        one["lying"].update(made(shared=0.05))
        self.assertFalse(final.test_c(one))
        del one["lying"]["shared"]
        self.assertFalse(final.test_c(one))

    def test_verdict(self):
        f = found()
        self.assertEqual(final.verdict(f, True, True, True), "SHARED")
        self.assertEqual(final.verdict(f, True, False, True), "MIXED")
        self.assertEqual(final.verdict(f, False, False, False), "MOSTLY SEPARATE")
        self.assertIn("NO VERDICT", final.verdict(found(own=0.05), True, True, True))

    def test_language(self):
        self.assertIn("FALSE ANSWER", final.language_reading(found(language=0.19)))
        self.assertIn("GENERAL", final.language_reading(found(language=0.21)))

    def test_report(self):
        t = tables()
        f = found()
        text = final.report(t, final.make_lists(t), f)
        for part in ("VERDICT: SHARED", "TEST B, same job?   PASS", "lone wolves: none", "FAIL  the lying heads on lying"):
            self.assertIn(part, text)


class TestRuns(unittest.TestCase):

    def test_every_behaviour(self):
        m = TinyHeads()
        chosen = {"one": {1: [2]}, "two": {0: [1], 2: [3]}}
        for kind in final.PROMPTS:
            pairs = pairs_for(m, kind if kind == "sentiment" else "flattery")
            out = final.swap_groups(m, kind, pairs, chosen)
            self.assertEqual({k: len(v) for k, v in out.items()}, {"A": 12, "B": 12, "one": 12, "two": 12})
            ask_a, ask_b = (list(map(f, pairs[:10])) for f in final.PROMPTS[kind])
            by_hand = m.swap(m.start(ask_a), m.start(ask_b), {1: [2]}, True)
            self.assertEqual(out["one"][:10], final.gaps(by_hand, pairs[:10]))


if __name__ == "__main__":
    unittest.main()
