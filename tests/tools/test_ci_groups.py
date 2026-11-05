"""Guard against incomplete CI coverage and fixtures selected in two groups."""

import unittest

from run_ci_group import GROUPS, SHARDS, check_coverage, check_shards


class CoverageTests(unittest.TestCase):
    def test_partition(self):
        self.assertEqual(check_coverage({"setup", "numeric", "jit"},
                         {"codegen": {"setup", "numeric"}, "execution": {"jit"}}), [])

    def test_new_suite_cannot_disappear(self):
        self.assertIn("new: selected 0 times (expected once)",
                      check_coverage({"old", "new"}, {"codegen": {"old"}}))

    def test_cross_group_fixture_is_rejected(self):
        self.assertIn("setup: selected 2 times (expected once)",
                      check_coverage({"setup", "a", "b"},
                                     {"first": {"setup", "a"}, "second": {"setup", "b"}}))

    def test_empty_group_and_unknown_test(self):
        problems = check_coverage({"a"}, {"first": {"a", "extra"}, "second": set()})
        self.assertIn("second: no tests selected", problems)
        self.assertIn("extra: absent from full inventory", problems)


class ShardTests(unittest.TestCase):
    def test_shards_partition_the_groups(self):
        self.assertEqual(check_shards(SHARDS, GROUPS, len(SHARDS)), [])

    def test_group_missing_from_every_shard_is_rejected(self):
        self.assertIn("tools: in 0 shards (expected one)",
                      check_shards((("codegen",), ("execution", "schedule")), GROUPS, 2))

    def test_group_in_two_shards_is_rejected(self):
        self.assertIn("codegen: in 2 shards (expected one)",
                      check_shards((("codegen",), ("codegen", "execution", "schedule", "tools")),
                                   GROUPS, 2))

    def test_unknown_group_and_wrong_count_are_rejected(self):
        problems = check_shards((tuple(GROUPS), ("typo",)), GROUPS, 3)
        self.assertIn("typo: shard names an unknown group", problems)
        self.assertIn("2 shards defined, but CI runs 3", problems)


if __name__ == "__main__":
    unittest.main()
