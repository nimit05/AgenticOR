"""fora.memory: shared and private JSONL research memory (offline)."""

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from fora.memory import KINDS, Memory

ROOT = Path(__file__).resolve().parent.parent


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="fora-memory-")
        self.root = Path(self.tmp.name)
        self.memory = Memory(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_add_stamps_and_stores(self):
        rid = self.memory.add("algorithms", {"name": "greedy repair", "worked_on": "tight capacities"}, problem="p1")
        rows = [json.loads(line) for line in (self.root / "memory" / "algorithms.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], rid)
        self.assertEqual(rows[0]["problem"], "p1")
        self.assertIsInstance(rows[0]["time"], float)
        self.assertEqual(rows[0]["name"], "greedy repair")
        with self.assertRaises(ValueError):
            self.memory.add("gossip", {})
        with self.assertRaises(TypeError):
            self.memory.add("failures", ["not", "a", "dict"])

    def test_query_ranks_by_overlap_then_recency(self):
        m = self.memory
        m.add("mathematics", {"claim": "cover inequalities for knapsack rows"}, problem="a")
        time.sleep(0.01)
        m.add("mathematics", {"claim": "lifted cover inequalities strengthen knapsack capacity rows"}, problem="b")
        time.sleep(0.01)
        m.add("mathematics", {"claim": "flow conservation for routing"}, problem="c")
        time.sleep(0.01)
        m.add("mathematics", {"claim": "knapsack cover"}, problem="d")
        names = [r["problem"] for r in m.query("mathematics", text="knapsack capacity cover inequalities")]
        self.assertEqual(names, ["b", "a", "d"])  # 4, 3, 2 words; the routing record shares none
        self.assertEqual([r["problem"] for r in m.query("mathematics")], ["d", "c", "b", "a"])  # newest first
        self.assertEqual([r["problem"] for r in m.query("mathematics", limit=2)], ["d", "c"])
        self.assertEqual([r["problem"] for r in m.query("mathematics", problem="c")], ["c"])
        self.assertNotIn("b", [r["problem"] for r in m.query("mathematics", exclude_problem="b")])
        self.assertEqual(m.query("literature", text="anything"), [])  # no file yet

    def test_private_store_is_separate(self):
        self.memory.add("failures", {"case": "shared failure on tight rows"}, problem="p")
        self.memory.add("failures", {"case": "sealed stress case on tight rows"}, problem="p", private=True)
        self.assertTrue((self.root / "memory_private" / "failures.jsonl").is_file())
        shared = self.memory.query("failures", text="tight rows")
        self.assertEqual([r["case"] for r in shared], ["shared failure on tight rows"])
        both = self.memory.query("failures", text="tight rows", private=True)
        self.assertEqual(len(both), 2)
        self.assertEqual(sum(bool(r.get("private")) for r in both), 1)
        self.assertNotIn("sealed", self.memory.digest("tight rows"))

    def test_digest(self):
        self.assertEqual(self.memory.digest("anything"), "")
        self.memory.add("literature", {"title": "Branch and price for unsplittable flows", "year": 2000}, problem="x")
        self.memory.add("mathematics", {"claim": "cover cuts are valid for unsplittable flows", "conjecture": True},
                        problem="y")
        self.memory.add("algorithms", {"name": "unrelated scheduling heuristic"}, problem="z")
        text = self.memory.digest("unsplittable flows with cover cuts")
        self.assertIn("[literature from x]", text)
        self.assertIn("CONJECTURE (unverified)", text)
        self.assertNotIn("scheduling", text)
        self.assertNotIn("from y", self.memory.digest("unsplittable flows", exclude_problem="y"))
        self.assertEqual(len(self.memory.digest("unsplittable flows", limit=1).splitlines()), 2)

    def test_torn_lines_are_skipped(self):
        self.memory.add("experiments", {"result": "ok"})
        with (self.root / "memory" / "experiments.jsonl").open("a") as f:
            f.write('{"result": "half writ')
        self.assertEqual(len(self.memory.query("experiments")), 1)

    def test_concurrent_threads(self):
        def work(i):
            for j in range(25):
                self.memory.add("experiments", {"worker": i, "n": j})

        threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(self.memory.query("experiments", limit=1000)), 200)

    def test_concurrent_processes(self):
        script = ("import sys\nfrom pathlib import Path\nfrom fora.memory import Memory\n"
                  "m = Memory(Path(sys.argv[1]))\n"
                  "for j in range(50):\n    m.add('failures', {'process': sys.argv[2], 'n': j, 'pad': 'x' * 2000})\n")
        procs = [subprocess.Popen([sys.executable, "-c", script, str(self.root), str(i)], cwd=ROOT) for i in range(3)]
        for p in procs:
            self.assertEqual(p.wait(timeout=30), 0)
        lines = (self.root / "memory" / "failures.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 150)
        self.assertTrue(all(json.loads(line)["pad"] == "x" * 2000 for line in lines))

    def test_kinds(self):
        self.assertEqual(KINDS, ("literature", "algorithms", "mathematics", "failures", "experiments"))


if __name__ == "__main__":
    unittest.main()
