"""Prints shift's time over halves' per case and pass from bf16_load.cpp.

Above 1, the halves form cstyle.cpp renders is faster under clang. The
min-max columns are the spread of each variant's passes over the layers.
    python3 summarize.py pass1.csv pass2.csv
"""
import csv
import sys

for path in sys.argv[1:]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    print(path)
    for case in dict.fromkeys(r["case"] for r in rows):
        v = {r["variant"]: r for r in rows if r["case"] == case}
        h, s = v["halves"], v["shift"]
        ratio = float(s["per_token_ms"]) / float(h["per_token_ms"])
        spread = "" if case == "token" else (
            f"  halves {h['min_ms']}-{h['max_ms']} ms, shift {s['min_ms']}-{s['max_ms']} ms per pass")
        print(f"  {case}: halves {h['per_token_ms']} ms, shift {s['per_token_ms']} ms per token, "
              f"shift/halves {ratio:.3f}{spread}")
