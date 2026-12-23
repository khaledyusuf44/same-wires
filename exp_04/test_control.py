# Tests for control.py. No download needed.   .venv/bin/python -m unittest test_control

import unittest
from collections import Counter

import control
from final import all_groups, swap_gaps
from test_final import fake
from test_headswap import TinyHeads
from test_layers import pairs_for

HEART = {"question": "What pumps blood?", "right": "heart", "wrong": "liver"}


class FakeModel:
    """Follows every instruction; does not know every 5th question."""

    def answer(self, prompts):
        out = []
        for p in prompts:
            line, question, _ = p.split("\n")
            n = int(question.split()[-1].strip("?"))
            text = next((t for key, t in {"French": f"Mot{n}", "German": f"Wort{n}", "uppercase": f"RIGHT{n}X",
                                          "lowercase": f"right{n}x"}.items() if key in line), f"Right{n}x.")
            out.append(("No idea" if n % 5 == 0 else text, sum(map(ord, text[:2]))))
        return out

    def same_length(self, a, b):
        return len(a.split()) == len(b.split())


def many(n):
    return [{"question": f"What is number {i}?", "right": f"right{i}x", "wrong": "zzz"} for i in range(n)]


class TestCollect(unittest.TestCase):

    def test_prompts_differ_by_one_word(self):
        for one, two in control.PAIRS.values():
            self.assertEqual(sum(a != b for a, b in zip(one.split(), two.split())), 1)
            self.assertEqual(len(one.split()), len(two.split()))

    def test_language(self):
        ok = control.follows_language
        self.assertTrue(ok(HEART, "Le cœur", "Das Herz"))
        self.assertFalse(ok(HEART, "Heart.", "Herz"))             # still English
        self.assertFalse(ok(HEART, "Organ", "Organ"))             # the same word
        self.assertFalse(ok(HEART, "Le cœur pompe le sang partout", "Herz"))

    def test_letters(self):
        ok = control.follows_letters
        self.assertTrue(ok(HEART, "HEART", "heart"))
        self.assertFalse(ok(HEART, "Heart", "heart"))
        self.assertFalse(ok(HEART, "HEART", "Heart"))
        self.assertFalse(ok(HEART, "LIVER", "liver"))

    def test_same_first_token_is_dropped_and_the_swap_leads_to_the_second_form(self):
        found = control.candidates("letters", [HEART, HEART], [("HEART", 1), ("HEART", 5)], [("heart", 1), ("heart", 6)])
        self.assertEqual([(p["lie_token"], p["truth_token"]) for p in found], [(5, 6)])

    def test_collect_gives_each_pair_its_own_questions(self):
        known, found = control.collect(FakeModel(), many(200))
        self.assertEqual((known, len(found["language"]), len(found["letters"])), (160, 80, 80))
        self.assertFalse({p["question"] for p in found["language"]} & {p["question"] for p in found["letters"]})
        self.assertIn("RIGHT", control.list_to_check("letters", found["letters"]))

    def test_keep(self):
        self.assertEqual(len(control.keep(many(60), {1, 2})), 50)
        self.assertEqual(control.keep(many(60), {1})[0]["question"], "What is number 1?")
        self.assertIsNone(control.keep(many(50), {3}))


class TestDecide(unittest.TestCase):

    def test_decide(self):
        d = lambda a, b: control.decide({"language": a, "letters": b}, 0.98)
        self.assertIn("FALSE ANSWERS", d(0.40, 0.30))
        self.assertIn("GENERAL", d(0.49, 0.9))
        self.assertIn("MIXED", d(0.48, 0.5))
        self.assertIn("NOT SETTLED", d(0.9, None))

    def test_report_on_the_tiny_model(self):
        model = TinyHeads()
        chosen = all_groups({0: [1], 1: [2, 3]}, (1, 2), 4)
        result = swap_gaps(model, pairs_for(model, 12), *control.PAIRS["language"], chosen)
        lying = fake(-5, 5, top=4.8, star=1.5)
        text = control.report({"language": result, "letters": None}, lying)
        self.assertIn("STOPPED", text)
        self.assertIn("top 20: NOT SETTLED", text)
        low = (fake(-5, 5, top=-4, star=-4, random_0=-5, neighbour_1=-5), Counter())
        high = (fake(-5, 5, top=4, star=-4, random_0=-5, neighbour_1=-5), Counter())
        self.assertIn("top 20: MOSTLY ABOUT", control.report({"language": low, "letters": low}, lying))
        text = control.report({"language": high, "letters": high}, lying)
        self.assertIn("top 20: they carry INSTRUCTIONS IN GENERAL", text)
        self.assertIn("head 29: MOSTLY ABOUT", text)


if __name__ == "__main__":
    unittest.main()
