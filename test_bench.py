import subprocess
import sys
import time
import unittest

from generate import generate
from life import best_overlap, normalize, parse, recurs_within, render, run, step, verify
from run_eval import BUDGET_NOTE, CorePool, build_prompt, extract_answer, format_budget, score

BLINKER_V = parse(".#.\n.#.\n.#.")
BLINKER_H = parse("...\n###\n...")
BLOCK = parse("##\n##")
GLIDER = parse(".#.\n..#\n###")


class LifeTest(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(step(BLOCK), BLOCK)
        self.assertEqual(step(BLINKER_V), BLINKER_H)
        self.assertEqual(step(parse("#")), frozenset())
        self.assertEqual(run(GLIDER, 4), frozenset((r + 1, c + 1) for r, c in GLIDER))

    def test_parse_render(self):
        self.assertEqual(render(GLIDER), ".#.\n..#\n###")
        self.assertEqual(parse("O.O\n.O"), parse("#.#\n.#."))
        self.assertEqual(render(parse("...\n.#.\n...")), "#")
        with self.assertRaises(ValueError):
            parse("#a#")

    def test_recurs_within(self):
        self.assertTrue(recurs_within(BLOCK, 1))
        self.assertTrue(recurs_within(BLINKER_V, 2))
        self.assertFalse(recurs_within(BLINKER_V, 1))
        self.assertTrue(recurs_within(GLIDER, 4))  # translation counts
        self.assertFalse(recurs_within(GLIDER, 3))

    def test_verify(self):
        self.assertEqual(verify(BLINKER_V, BLINKER_H, 1), (True, 1.0))
        self.assertFalse(verify(BLINKER_V, BLINKER_H, 2)[0])  # only step N counts
        self.assertTrue(verify(BLINKER_V, BLINKER_H, 3)[0])
        self.assertTrue(verify(GLIDER, GLIDER, 4)[0])  # up to translation
        self.assertFalse(verify(GLIDER, GLIDER, 3)[0])
        # extra live cells anywhere on the grid fail the match
        self.assertFalse(verify(BLOCK | {(50, 50), (50, 51), (51, 50), (51, 51)}, BLOCK, 5)[0])

    def test_best_overlap(self):
        self.assertEqual(best_overlap(BLOCK, normalize({(9, 9), (9, 10), (10, 9), (10, 10)})), 1.0)
        self.assertEqual(best_overlap(BLOCK, parse("#")), 0.25)
        self.assertEqual(best_overlap(BLOCK, frozenset()), 0.0)


class TaskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = generate(count=200, m=5, n=10, density=0.5, seed=123)

    def test_reference_solves(self):
        for t in self.tasks:
            self.assertTrue(verify(parse(t["reference"]), parse(t["target"]), t["n"])[0], t["id"])

    def test_target_not_on_a_cycle(self):
        # otherwise running the target forward would give a free answer
        for t in self.tasks:
            self.assertFalse(recurs_within(parse(t["target"]), 200), t["id"])

    def test_unique_and_deterministic(self):
        self.assertEqual(len({t["target"] for t in self.tasks}), len(self.tasks))
        self.assertEqual(generate(count=20, m=5, n=10, density=0.5, seed=123), self.tasks[:20])


class ScoringTest(unittest.TestCase):
    task = {"id": "x", "m": 3, "n": 3, "target": render(BLINKER_H), "reference": render(BLINKER_V)}

    def test_extract_answer(self):
        self.assertEqual(extract_answer("<answer>a</answer> then <answer>\n#.\n.#\n</answer>"), "#.\n.#")
        self.assertEqual(extract_answer("<answer>\n```\n##\n```\n</answer>"), "##")
        self.assertIsNone(extract_answer("no tags"))

    def test_score(self):
        self.assertTrue(score(self.task, "<answer>\n#\n#\n#\n</answer>")["solved"])
        self.assertFalse(score(self.task, "<answer>###</answer>")["solved"])  # matches at step 2, not 3
        self.assertEqual(score(self.task, "nothing")["error"], "no <answer> block")
        self.assertIn("unparseable", score(self.task, "<answer>#?#</answer>")["error"])
        r = score(self.task, "<answer>##\n##</answer>")
        self.assertFalse(r["solved"])
        self.assertGreater(r["overlap"], 0)

    def test_prompt(self):
        p = build_prompt(self.task)
        self.assertIn("###", p)
        self.assertIn("after exactly 3 steps", p)
        self.assertNotIn("3x3", p)
        self.assertIn("fits within a 3x3 square", build_prompt(self.task, reveal_size=True))
        p = build_prompt(self.task, notes=(BUDGET_NOTE.format(budget=format_budget(2)),))
        self.assertIn("exists.\n\nYou have 2 hours to solve it.\n\nWrite your", p)
        self.assertEqual([format_budget(h) for h in (1, 3, 0.5)], ["1 hour", "3 hours", "30 minutes"])


class CorePoolTest(unittest.TestCase):
    def test_disjoint_sets(self):
        pool = CorePool("0-4,8", 2)
        self.assertEqual(pool.free, [(0, 1), (2, 3), (4, 8)])
        a = pool.acquire()
        pool.release(a)
        self.assertEqual(sorted(pool.free), [(0, 1), (2, 3), (4, 8)])


@unittest.skipUnless(sys.platform.startswith("linux"), "reap.py needs Linux")
class ReapTest(unittest.TestCase):
    def test_kills_detached_leftovers(self):
        marker = f"sleep {7000 + int(time.time()) % 1000}"
        subprocess.run([sys.executable, "reap.py", "--", "sh", "-c", f"setsid nohup {marker} >/dev/null 2>&1 & echo ok"],
                       check=True, capture_output=True)
        time.sleep(0.5)
        self.assertEqual(subprocess.run(["pgrep", "-f", marker], capture_output=True).stdout, b"")

    def test_pins_cpus(self):
        out = subprocess.run([sys.executable, "reap.py", "--cpus", "0", "--", sys.executable, "-c",
                              "import os; print(sorted(os.sched_getaffinity(0)))"], capture_output=True, text=True)
        self.assertEqual(out.stdout.strip(), "[0]")


if __name__ == "__main__":
    unittest.main()
