"""Reply parsing (a1_text) and static facts of generated code (a2_static)."""

import unittest

from fora.agents import a2_static as static
from fora.agents.a1_text import blocks, clip, code_block, json_block
from tests.test_a1a2_samples import CRASH, GREEDY, MIP_SOLVER


class ReplyTest(unittest.TestCase):
    def test_python_and_json_blocks_in_either_order(self):
        code = "def solve(instance, t):\n    d = {'a': {1: 2}}\n    return d\n"
        meta = '{"mapping": {"R1": "x"}, "notes": "n"}'
        for reply in (f"Text\n```python\n{code}```\n\n```json\n{meta}\n```\n",
                      f"```json\n{meta}\n```\nthen\n```python\n{code}```"):
            self.assertEqual(code_block(reply), code)
            self.assertEqual(json_block(reply)["mapping"], {"R1": "x"})

    def test_unterminated_block_and_bare_json(self):
        self.assertEqual(blocks("```python\nx = 1\n"), [("python", "x = 1")])
        self.assertEqual(json_block('Answer: {"a": 1} done'), {"a": 1})

    def test_errors_are_specific(self):
        with self.assertRaises(ValueError) as caught:
            json_block('```json\n{"a": 1,}\n```')
        self.assertIn("not valid JSON", str(caught.exception))
        with self.assertRaises(ValueError):
            code_block("I would write a solver.")

    def test_clip(self):
        text = "a" * 100 + "b" * 100
        clipped = clip(text, 50)
        self.assertTrue(clipped.startswith("a") and clipped.endswith("b"))
        self.assertIn("omitted", clipped)


class StaticTest(unittest.TestCase):
    def test_facts(self):
        mip = static.analyse(MIP_SOLVER)
        self.assertTrue(mip.exports_model and mip.mip_api and mip.calls_separate)
        self.assertEqual(mip.blocks, 1)
        greedy = static.analyse(GREEDY)
        self.assertFalse(greedy.exports_model or greedy.mip_api)
        self.assertEqual(greedy.missing_exports()[:3], ["VARIABLES", "export_model()", "to_variables()"])
        self.assertEqual(static.contract_gaps(greedy, needs_mip=False), [])
        self.assertEqual(len(static.contract_gaps(greedy, needs_mip=True)), 1)

    def test_contract_gaps(self):
        gaps = static.contract_gaps(static.analyse(CRASH), needs_mip=False)
        self.assertIn("No `# EVOLVE-BLOCK-START`", gaps[0])
        nested = "# EVOLVE-BLOCK-START\n# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n"
        self.assertIn("cannot nest", static.contract_gaps(static.analyse(nested), needs_mip=False)[0])
        self.assertIn("line 2", static.syntax_error("x = 1\ndef f(:\n"))


if __name__ == "__main__":
    unittest.main()
