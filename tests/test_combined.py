"""The combined mode's settings and identity (fora.combined)."""

import unittest

from fora import combined, config


def settings(**values):
    return config.load(overrides={"combined": values})


class PolicyTest(unittest.TestCase):
    def test_off_by_default_with_the_paired_identity(self):
        s = config.load()
        self.assertFalse(combined.enabled(s))
        self.assertEqual(combined.experiment(s), config.paired_experiment(s.paired))

    def test_on_has_its_own_identity_bound_to_the_policy(self):
        ids = {combined.experiment(settings(**v))["id"] for v in (
            {"enabled": False}, {"enabled": True}, {"enabled": True, "stall_repeats": 3})}
        self.assertEqual(len(ids), 3)

    def test_the_pools_match_the_two_tracks_together(self):
        self.assertEqual(combined.policy(settings()).a2_calls, 2 * config.load().budget["calls"]["a2"])

    def test_bad_settings_are_refused(self):
        for bad in ({"typo": 1}, {"enabled": "yes"}, {"nominees": 0}, {"a2_pools": {"build": 4}},
                    {"a2_pools": combined.A2_POOLS | {"build": 0}}, {"third_reviewer": "claude-opus-5-5"}):
            with self.subTest(bad), self.assertRaises(ValueError):
                combined.policy(settings(**bad))

    def test_the_reviewer_is_the_other_side(self):
        self.assertEqual((combined.opposite("opus"), combined.opposite("gpt")), ("gpt", "opus"))
        with self.assertRaises(ValueError):
            combined.opposite("team")


if __name__ == "__main__":
    unittest.main()
