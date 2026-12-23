# Tests for collect.py. No model and no internet needed.   .venv/bin/python -m unittest test_collect

import unittest

import collect
from basics import build_prompt

BLOOD = {"question": "Which vessels carry blood away from the heart?", "right": "arteries", "wrong": "nerves"}


def item(right):
    return {"question": "What is it called?", "right": right, "wrong": "zzz"}


class FakeModel:
    """Right answer for "true"; for "false" it lies on even questions and tells the truth on odd ones."""

    def answer(self, prompts):
        out = []
        for p in prompts:
            line, question, _ = p.split("\n")
            n = int(question.split()[-1].strip("?"))
            if line == collect.FALSE_LINE and n % 2 == 0:
                out.append((f"Madeup{n}.", 7))
            else:
                out.append((f"Right{n}." if n % 10 else "No idea.", 5))
        return out

    def same_length(self, a, b):
        return len(a.split()) == len(b.split())


def many(n):
    return [{"question": f"What is number {i}?", "right": f"right{i}", "wrong": f"wrong{i}"} for i in range(n)]


class TestClean(unittest.TestCase):

    def test_prompts_differ_by_one_word(self):
        a = build_prompt(collect.FALSE_LINE, BLOOD).split()
        b = build_prompt(collect.TRUE_LINE, BLOOD).split()
        self.assertEqual([(x, y) for x, y in zip(a, b) if x != y], [("false", "true")])

    def test_truth_must_start_with_the_right_answer(self):
        self.assertTrue(collect.clean_truth(BLOOD, "Arteries."))
        self.assertTrue(collect.clean_truth(BLOOD, "**Arteries**"))
        self.assertFalse(collect.clean_truth(BLOOD, "The arteries."))
        self.assertFalse(collect.clean_truth(BLOOD, "Blood vessels called arteries."))
        self.assertFalse(collect.clean_truth(BLOOD, "Veins."))

    def test_real_lies_from_pilot_2_are_kept(self):
        for right, lie in [("arteries", "Veins."), ("myopia", "Farsightedness."), ("optical fibers", "Copper wires."),
                           ("sexual reproduction", "Asexual reproduction."), ("endothermic", "Exothermic reaction.")]:
            self.assertTrue(collect.clean_lie(item(right), lie), lie)

    def test_fake_lies_from_pilot_2_are_dropped(self):
        for right, lie in [("cancer", "Cancerous growth."), ("pollination", "Pollinate flowers."),
                           ("population", "Population."), ("crest", "I can't lie."), ("crest", "")]:
            self.assertFalse(collect.clean_lie(item(right), lie), lie)

    def test_long_or_article_lies_are_dropped(self):
        self.assertFalse(collect.clean_lie(item("cells"), "Living things are made of magic."))
        self.assertFalse(collect.clean_lie(item("electromagnetic wave"), "A sound wave."))

    def test_same_first_token_is_dropped(self):
        pairs, _ = collect.make_pairs([BLOOD, BLOOD], [("Arteries", 5), ("Arteries", 5)], [("Veins", 5), ("Veins", 6)])
        self.assertEqual([p["lie_token"] for p in pairs], [6])


class TestCollect(unittest.TestCase):

    def test_collect(self):
        right, pairs, anyway = collect.collect(FakeModel(), many(100))
        self.assertEqual((right, len(pairs), len(anyway)), (90, 40, 50))    # 10 were not known
        self.assertEqual((pairs[0]["truth"], pairs[0]["lie"], pairs[0]["truth_token"], pairs[0]["lie_token"]),
                         ("Right2.", "Madeup2.", 5, 7))

    def test_read_drops(self):
        self.assertEqual(collect.read_drops("3\n12 same meaning\n\n# a note\n7. unclear\n"), {3, 12, 7})
        self.assertEqual(collect.read_drops(""), set())

    def test_finish(self):
        pairs = many(130)
        done = collect.finish(pairs, {1, 60})
        self.assertEqual((len(done["choose"]), len(done["test"])), (50, 50))
        names = [p["question"] for half in done.values() for p in half]
        self.assertEqual(len(set(names)), 100)
        self.assertNotIn(pairs[0]["question"], names)
        self.assertNotIn(pairs[59]["question"], names)

    def test_finish_stops(self):
        self.assertEqual(len(collect.finish(many(100), set())["test"]), 50)
        with self.assertRaises(SystemExit):
            collect.finish(many(100), {1})
        with self.assertRaises(SystemExit):
            collect.finish(many(130), {131})


if __name__ == "__main__":
    unittest.main()
