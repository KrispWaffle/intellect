# Benchmarks

This directory holds two things:

- [`suite/`](suite/): the live benchmark programs run by `intellect bench --suite`
  (see [`docs/benchmarks.md`](../docs/benchmarks.md#benchmark-suite)).
- [`studies/`](studies/): one Markdown writeup per ad-hoc performance study
  (`benchmarks/studies/<date>-<topic>.md`), recording the machine, commands,
  tables, and conclusions.

Do not commit raw CSVs, logs, generated sources, patches, or one-off runner
scripts to `main`. Keep them under ignored `build/`, or tag a study branch
(for example `bench/<date>-<topic>`) and link it from the study writeup if the
raw capture is worth preserving. `tools.suite_policy` enforces this layout.

## Historical raw artifacts

Raw captures and scripts from the October–November 2026 studies were removed
from `main` after archiving them on the `bench-archive-2026-11` tag. Read any
archived file locally with:

```sh
git show bench-archive-2026-11:benchmarks/<study>/<file>
```
