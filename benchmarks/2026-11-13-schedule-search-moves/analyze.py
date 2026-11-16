#!/usr/bin/env python3
"""analyze.py: the tables of README.md from the runs' CSV files.

    python3 analyze.py cpu > analysis-cpu.txt
    python3 analyze.py cuda > analysis-cuda.txt

One line per search of run 1, with run 2 beside it: the selected plan, the
requested and selected times, how many plans the search measured and
rejected, its rounds, how many moves the selection is from the requested plan
(see search_moves.cpp), and whether it completed. Run 2's selection is given
where it differs.
"""
import csv
import sys


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    device = sys.argv[1]
    first, second = rows(f"{device}-run1.csv"), rows(f"{device}-run2.csv")
    key = lambda r: (r["case"], r["backend"], r["mode"], r["threads"], r["budget_s"])
    again = {key(r): r for r in second}
    print("| Kernel | Backend | Mode | Budget | Requested | Selected | Requested ms | Selected ms | "
          "Measured | Rejected | Rounds | Moves | Complete | Run 2 |")
    print("|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---|---|---|")
    same = different = 0
    for r in first:
        other = again.get(key(r))
        if other is None:
            note = "no such search"
        elif other["selected"] == r["selected"]:
            note = f"same plan, {other['selected_ms']} ms"
            same += 1
        else:
            note = f"`{other['selected']}`, {other['selected_ms']} ms"
            different += 1
        backend = r["backend"] + (f", {r['threads']} thread" + ("s" if r["threads"] != "1" else "")
                                  if device == "cpu" else "")
        print(f"| {r['case']} | {backend} | {r['mode']} | {r['budget_s']} s | `{r['requested']}` | "
              f"`{r['selected']}` | {r['requested_ms']} | {r['selected_ms']} | {r['measured']} | "
              f"{r['rejected']} | {r['rounds']} | {r['moves']} | {r['complete']} | {note} |")
    count = lambda moves: sum(1 for r in first if r["moves"] == moves)
    budget = sum(1 for r in first if r["complete"] == "no")
    print()
    print(f"{len(first)} searches in run 1: {count('0')} kept the requested plan, {count('1')} selected a "
          f"plan one move away and {count('2+')} one further away; {budget} ran out of budget. Run 2 "
          f"selected the same plan in {same} and another in {different}.")


if __name__ == "__main__":
    main()
