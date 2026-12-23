# Tests for heads.py, on the tiny made-up Qwen from test_layers.py.   .venv/bin/python -m unittest test_heads

import contextlib
import io
import json
import os
import random
import tempfile
import unittest

import heads
from test_headswap import TinyHeads
from test_layers import pairs_for


class TestHeads(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.m = TinyHeads()
        cls.pairs = pairs_for(cls.m, 12)              # two groups: 10 and 2

    def sweep(self, folder, skip=True, model=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return heads.sweep(model or self.m, self.pairs, skip, os.path.join(folder, "p.json"))

    def test_sweep_covers_every_head(self):
        with tempfile.TemporaryDirectory() as folder:
            found = self.sweep(folder)
        self.assertEqual(len(found), 2 + 3 * 4)
        self.assertTrue(all(len(g) == 12 for g in found.values()))

    def test_goes_on_after_a_stop_with_the_same_result(self):
        class Breaks(TinyHeads):
            starts = 0

            def start(self, prompts):
                self.starts += 1
                if self.starts > 2:                    # stops when the second group begins
                    raise KeyboardInterrupt
                return super().start(prompts)

        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            with self.assertRaises(KeyboardInterrupt):
                self.sweep(a, model=Breaks())
            with open(os.path.join(a, "p.json")) as file:
                self.assertEqual(json.load(file)["finished"], 10)
            self.assertEqual(self.sweep(a), self.sweep(b))

    def test_old_progress_from_other_questions_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "p.json"), "w") as file:
                json.dump({"questions": ["other"], "finished": 0, "gaps": {}}, file)
            with self.assertRaises(AssertionError):
                self.sweep(folder)

    def test_code_checks_compare_with_step_2(self):
        import layers
        with contextlib.redirect_stdout(io.StringIO()):
            f, t, swapped, _ = layers.measure(self.m, self.pairs)
        step_2 = {"false": f, "true": t, **{f"{k} {l}": g for (k, l), g in swapped.items()}}
        self.assertTrue(all(c[2] for c in heads.code_checks(self.m, self.pairs, step_2, (0, 1))))
        step_2["heads 1"] = [x + 5 for x in step_2["heads 1"]]
        self.assertEqual([c[2] for c in heads.code_checks(self.m, self.pairs, step_2, (0, 1))], [True, True, False])

    def test_together(self):
        out = heads.together(self.m, self.pairs, [2, 0, 1, 3], True, layer=1)
        self.assertEqual(list(out), [1, 2, 4])
        with tempfile.TemporaryDirectory() as folder:
            one = self.sweep(folder)["1.2"]
        self.assertTrue(all(abs(x - y) < 1e-4 for x, y in zip(out[1], one)))

    def test_table_report_chart(self):
        rng = random.Random(0)
        found = {"false": [-5.0] * 50, "true": [5.0] * 50}
        for layer in range(36):
            for head in range(32):
                found[f"{layer}.{head}"] = [-5 + rng.gauss(0, 0.05)] * 50
        found["19.7"], found["19.3"], found["23.1"] = [0.5] * 50, [0.4] * 50, [-3.0] * 50
        rows = heads.make_table(found)
        self.assertEqual([(r["rank"], r["layer"], r["head"]) for r in rows[:3]], [(1, 19, 7), (2, 19, 3), (3, 23, 1)])
        self.assertAlmostEqual(rows[0]["back"], 0.55)
        text = heads.report(rows, found, [("x", "", True)], "test", {1: [0.5] * 50})
        self.assertIn("1152 heads", text)
        self.assertIn("best  1:   55% back, truth ahead 50 of 50", text)
        with tempfile.TemporaryDirectory() as folder:
            heads.save_table(rows, f"{folder}/t.csv")
            again = heads.load_table(f"{folder}/t.csv")
            self.assertEqual(again, rows)
            picture = os.environ.get("CHART_TO", f"{folder}/t.png")
            heads.draw(again, picture)
            self.assertGreater(os.path.getsize(picture), 10000)


if __name__ == "__main__":
    unittest.main()
