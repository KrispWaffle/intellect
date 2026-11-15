"""Every search of before-*-run1.csv beside after-*-run1.csv, and the totals of
both runs: python3 analyze.py cpu|cuda. Times are the search's own medians in
ms per run of the kernel; ratio is after's selected time over before's."""
import csv
import statistics
import sys


def load(name):
    with open(name) as f:
        return {(r["case"], r["backend"], r["mode"], r["threads"]): r for r in csv.DictReader(f)}


device = sys.argv[1]
runs = {(build, run): load(f"{build}-{device}-run{run}.csv") for build in ("before", "after") for run in (1, 2)}
keys = list(runs[("before", 1)])
print(f"{'case':<40} {'mode':<8} {'thr':>3} | {'before: selected':<44} {'ms':>9} {'plans':>5} {'rnd':>3} {'s':>6} {'done':>4} | "
      f"{'after: selected':<52} {'ms':>9} {'plans':>5} {'rnd':>3} {'s':>6} | {'ratio':>5}")
for key in keys:
    b, a = runs[("before", 1)][key], runs[("after", 1)][key]
    name = f"{key[0]} {key[1]}"
    ratio = float(a["selected_ms"]) / float(b["selected_ms"])
    print(f"{name:<40} {key[2]:<8} {key[3]:>3} | {b['selected']:<44} {float(b['selected_ms']):>9.4g} {b['measured']:>5} {b['rounds']:>3} "
          f"{float(b['search_s']):>6.2f} {b['complete']:>4} | {a['selected']:<52} {float(a['selected_ms']):>9.4g} {a['measured']:>5} "
          f"{a['rounds']:>3} {float(a['search_s']):>6.2f} | {ratio:>5.2f}")
print()
for run in (1, 2):
    for build in ("before", "after"):
        rows = runs[(build, run)].values()
        seconds = [float(r["search_s"]) for r in rows]
        print(f"run {run} {build:<6}: {len(seconds)} searches, {sum(seconds):7.1f} s searching, longest {max(seconds):6.2f} s, "
              f"{sum(int(r['measured']) for r in rows)} plans, {sum(r['complete'] == 'no' for r in rows)} stopped by the budget, "
              f"most rounds {max(int(r['rounds']) for r in rows)}")
    ratios = [float(runs[("after", run)][k]["selected_ms"]) / float(runs[("before", run)][k]["selected_ms"]) for k in keys]
    print(f"run {run}: after's selected time over before's, median {statistics.median(ratios):.3f}, "
          f"min {min(ratios):.3f}, max {max(ratios):.3f}; same plan selected in {sum(runs[('after', run)][k]['selected'] == runs[('before', run)][k]['selected'] for k in keys)} of {len(keys)}")
