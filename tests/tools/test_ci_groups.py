"""Guard against incomplete CI coverage and fixtures selected in two groups."""

import re
import unittest
from pathlib import Path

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
        self.assertEqual(check_shards(SHARDS, GROUPS), [])

    def test_group_missing_from_every_shard_is_rejected(self):
        self.assertIn("tools: in 0 shards (expected one)",
                      check_shards((("codegen",), ("execution", "schedule")), GROUPS))

    def test_group_in_two_shards_is_rejected(self):
        self.assertIn("codegen: in 2 shards (expected one)",
                      check_shards((("codegen",), ("codegen", "execution", "schedule", "tools")),
                                   GROUPS))

    def test_unknown_group_is_rejected(self):
        self.assertIn("typo: shard names an unknown group",
                      check_shards((tuple(GROUPS), ("typo",)), GROUPS))

    def test_workflow_runs_every_shard(self):
        workflow = (Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml").read_text()
        lists = re.findall(r"^\s+shard: \[([0-9, ]+)\]\s*$", workflow, re.M)
        self.assertEqual(len(lists), 1, "ci.yml has one matrix shard list")
        self.assertEqual([int(n) for n in lists[0].split(",")], list(range(1, len(SHARDS) + 1)),
                         "ci.yml's matrix shard list must match SHARDS in run_ci_group.py")


if __name__ == "__main__":
    unittest.main()
