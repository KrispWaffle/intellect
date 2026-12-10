"""Tests for clean_actions_caches.py: which Actions cache entries can be deleted.

    python3 tests/tools/test_clean_actions_caches.py
"""

from __future__ import annotations

import unittest

from clean_actions_caches import entries_to_delete


def entry(id_: int, ref: str, key: str, created_at: str, size_mb: int = 50) -> dict:
    return {
        "id": id_,
        "ref": ref,
        "key": key,
        "created_at": created_at,
        "size_in_bytes": size_mb * 2**20,
    }


SHA_OLD = "a" * 40
SHA_MID = "b" * 40
SHA_NEW = "c" * 40


class CleanActionsCachesTests(unittest.TestCase):
    def test_branch_caches_are_kept(self):
        entries = [
            entry(1, "refs/heads/main", f"ccache-gcc-13-debug-{SHA_OLD}", "2026-12-01T00:00:00Z"),
            entry(2, "refs/heads/main", f"ccache-gcc-13-debug-{SHA_NEW}", "2026-12-02T00:00:00Z"),
            entry(3, "refs/heads/feature", f"ccache-gcc-13-debug-{SHA_OLD}", "2026-12-02T00:00:00Z"),
        ]
        self.assertEqual(entries_to_delete(entries, is_open_fn=lambda _: False), [])

    def test_closed_pr_caches_are_all_deleted(self):
        entries = [
            entry(1, "refs/pull/42/merge", f"ccache-gcc-13-debug-{SHA_NEW}", "2026-12-02T00:00:00Z"),
            entry(2, "refs/pull/42/merge", "custom-key-without-hash", "2026-12-02T00:00:00Z"),
        ]
        found = entries_to_delete(entries, is_open_fn=lambda n: n != 42)
        self.assertEqual([e["id"] for e, _ in found], [1, 2])
        self.assertTrue(all("#42 is closed" in reason for _, reason in found))

    def test_open_pr_keeps_newest_per_stem_and_deletes_older(self):
        entries = [
            entry(1, "refs/pull/7/merge", f"ccache-gcc-13-debug-{SHA_OLD}", "2026-12-01T00:00:00Z"),
            entry(2, "refs/pull/7/merge", f"ccache-gcc-13-debug-{SHA_NEW}", "2026-12-03T00:00:00Z"),
            entry(3, "refs/pull/7/merge", f"ccache-gcc-13-debug-{SHA_MID}", "2026-12-02T00:00:00Z"),
            entry(4, "refs/pull/7/merge", f"ccache-clang-18-release-{SHA_OLD}", "2026-12-01T00:00:00Z"),
            entry(5, "refs/pull/7/merge", "non-hashed-key", "2026-12-01T00:00:00Z"),
        ]
        found = entries_to_delete(entries, is_open_fn=lambda _: True)
        self.assertEqual([e["id"] for e, _ in found], [1, 3])
        self.assertTrue(all("ccache-gcc-13-debug-<hash>" in reason for _, reason in found))

    def test_other_open_pr_does_not_supersede_this_pr(self):
        entries = [
            entry(1, "refs/pull/7/merge", f"ccache-gcc-13-debug-{SHA_OLD}", "2026-12-01T00:00:00Z"),
            entry(2, "refs/pull/8/merge", f"ccache-gcc-13-debug-{SHA_NEW}", "2026-12-02T00:00:00Z"),
        ]
        self.assertEqual(entries_to_delete(entries, is_open_fn=lambda _: True), [])


if __name__ == "__main__":
    unittest.main()
