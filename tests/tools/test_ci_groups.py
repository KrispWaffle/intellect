"""Guard against incomplete CI coverage and fixtures selected in two groups."""

import unittest

from run_ci_group import check_coverage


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


if __name__ == "__main__":
    unittest.main()
