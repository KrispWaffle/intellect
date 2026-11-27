"""Card #146's sweep: where Default's matmul plan is not the fastest, and
what a candidate rule would change.

    python3 card146.py rtx3060ti        # reads rtx3060ti-146-*-pass{1,2}-*.csv
    python3 card146.py rtx3060ti below1 below2 below3   # only those parts
    python3 card146.py --check-plans plans.csv rules    # a --plans dump against a rule
    python3 card146.py --confirm rtx3060ti [rules4]     # Default with the rules against main's

A shape's time for a variant is the mean of its two passes, and its spread
is the larger relative difference between the passes of the two variants
compared. `default` in the CSVs is the Default plan of the build that ran the
sweep; on main's recipe (commit bf565a6c and before card #146's rule) it is
main's plan.
"""
import csv
import glob
import math
import re
import statistics
import sys
from collections import defaultdict, namedtuple

PLAIN = ("scalar", "shared16", "shared32", "shared64")
VIEWS = ("copy_scalar", "copy16", "copy32", "copy64", "inplace16", "inplace32", "inplace64",
         "lcopy16", "lcopy32", "lcopy64", "default")
PARTS = ("below1", "below2", "below3", "beyond", "wide1", "wide2", "wideviews", "aligned")


Row = namedtuple("Row", "kind view b m k n")


def row_key(family, b, m, k, n):
    kind, view = ("plain", "none")
    for prefix in ("left", "right", "both", "qk", "pv"):
        if family == prefix or family.startswith(prefix + "-"):
            kind, view = "views", prefix
    return Row(kind, view, int(b), int(m), int(k), int(n))


def inventory():
    parts = defaultdict(list)
    with open("card146-inventory.txt") as f:
        for line in f:
            part, family, b, dims = line.split()
            if part not in PARTS:
                sys.exit(f"card146-inventory.txt names an unknown part {part}")
            parts[part].append(row_key(family, b[1:], *dims.split("x")))
    if set(parts) != set(PARTS):
        sys.exit(f"card146-inventory.txt lacks the parts {sorted(set(PARTS) - set(parts))}")
    return parts


def load(gpu, parts=PARTS, built="main"):
    rows = defaultdict(lambda: defaultdict(list))
    reasons = {}
    seen = defaultdict(set)
    expected = inventory()
    for part in parts:
        for p in ("pass1", "pass2"):
            timed = []
            for kind in ("plain", "views"):
                path = f"{gpu}-146-{part}-{p}-{kind}.csv"
                try:
                    f = open(path, newline="")
                except FileNotFoundError:
                    continue
                with f:
                    seen_here = set()
                    for r in csv.DictReader(f):
                        timed.append(row_key(r.get("family", r.get("view")) if kind == "plain"
                                             else r["view"], r["b"], r["m"], r["k"], r["n"]))
                        view = r.get("view", "none")
                        b = int(r["b"])
                        key = Row(kind, view, b, int(r["m"]), int(r["k"]), int(r["n"]))
                        if key in seen_here:
                            sys.exit(f"{path}: {key} twice")
                        seen_here.add(key)
                        if key in seen[p]:
                            # wideviews times again some right views of below;
                            # below's rows are the ones analysed.
                            if part != "wideviews":
                                sys.exit(f"{path}: {key} is in an earlier part too")
                            continue
                        seen[p].add(key)
                        for v in (PLAIN if kind == "plain" else VIEWS):
                            rows[key][v].append(float(r[v + "_ms"]))
                        reasons[key] = r["default_reason"]
                        if kind == "views" and view_variant(r["default_schedule"]) != plan(key, built_rule(built)):
                            sys.exit(f"{path}: {built} picks {plan(key, built_rule(built))} for {key}, "
                                     f"the sweep's Default {r['default_schedule']}")
                        if kind == "plain" and schedule_variant(r["default_schedule"]) != plan(key, built_rule(built)):
                            sys.exit(f"{path}: {built} picks {plan(key, built_rule(built))} for {key}, "
                                     f"the sweep's Default {r['default_schedule']}")
            if sorted(timed) != sorted(expected[part]):
                sys.exit(f"{gpu} {part} {p}: {len(timed)} rows timed, the inventory has {len(expected[part])}"
                         f" and they differ")
    missing = seen["pass1"] ^ seen["pass2"]
    if missing:
        sys.exit(f"{len(missing)} shapes are in one pass only, such as {sorted(missing)[0]}")
    return rows, reasons


def built_rule(name):
    return {} if name == "main" else RULES[name]


def schedule_variant(text):
    if text == "scalar":
        return "scalar"
    if "local(" not in text or "share(" not in text:
        sys.exit(f"a schedule that is neither scalar nor a shared tile: {text}")
    match = re.search(r"unroll\(\d+,(\d+)\)", text)
    return f"shared{16 * int(match.group(1))}" if match else "shared16"


def sized(b, m, k, n):
    return m >= 16 and n >= 16 and (b * m * n * k >= 1 << 24 or b * ((m + 63) // 64) * ((n + 63) // 64) >= 24)


def aligned(b, m, k, n):
    return b == 1 and m >= 16 and n >= 16 and k >= 128 and m % 16 == 0 and n % 16 == 0 and k % 16 == 0


def cuda_matmul(b, m, k, n, left_view, right_view, rule={}, left_copied=False):
    batched = b > 1
    blocks = b * ((m + 63) // 64) * ((n + 63) // 64)
    wide_blocks = b * ((m + 31) // 32) * ((n + 31) // 32)
    register = blocks >= 24
    ok = sized(b, m, k, n)
    if "aligned" in rule and aligned(b, m, k, n) and m * n >= rule.get("aligned_min_outputs", 0) and \
            not ("aligned_min_outputs" in rule and (left_view or right_view)):
        ok = True
    copy_shape = not batched and ((m <= 64 and sized(b, m, k, n)) or
                                  (k >= 1024 and n >= m and
                                   (sized(b, m, k, n) or (aligned(b, m, k, n) and m >= rule.get("copy_min_m", 16)))))
    if "left_copy3" in rule:
        tiles = sized(b, m, k, n) or (m % 16 == 0 and n % 16 == 0 and k % 16 == 0 and m >= 32 and k >= 1024)
        if "copy_max_elements" in rule:
            shape = m * k <= rule["copy_max_elements"] if m <= 64 else (k >= 1024 and n >= m)
        else:
            shape = m <= 64 or (k >= 1024 and n >= m)
        copy_shape = not batched and tiles and shape
    if ("left_copy2" in rule or "left_copy3" in rule) and left_copied and copy_shape:
        ok = True
    in_place = left_view or right_view
    left_only = not batched and left_view and not right_view
    if "left_copy2" in rule or "left_copy3" in rule:
        if left_only and copy_shape:
            return 0
    elif "left_copy" in rule:
        if left_only and ok and ((m <= 64 and sized(b, m, k, n)) or (k >= 1024 and n >= m)):
            return 0
    else:
        extents = m <= 64 and n <= 1024 and k <= 16384
        if "left_extents" in rule:
            extents = rule["left_extents"](m, k, n)
        if left_only and sized(b, m, k, n) and extents:
            return 0
    view_floor = not batched or "batched_views" in rule or \
        ("batched_views_not_left" in rule and not (left_view and not right_view))
    if not (view_floor and in_place and m >= 32 and n >= 32) and not ok:
        return 0
    if register:
        return 64
    padded_area_ratio = ((m + 31) // 32 * 32) * ((n + 31) // 32 * 32) / (((m + 15) // 16 * 16) * ((n + 15) // 16 * 16))
    over_views = "wide_views" in rule or ("wide_left_views" in rule and left_view)
    if (over_views or not in_place) and m >= 32 and n >= 32 and \
            wide_blocks >= rule.get("wide_min_blocks", 17) and padded_area_ratio <= rule.get("wide_max_padding", 2):
        return 32
    return 16


def plan(key, rule={}):
    kind, view, b, m, k, n = key
    if kind == "plain":
        tile = cuda_matmul(b, m, k, n, False, False, rule)
        return f"shared{tile}" if tile else "scalar"
    left, right = view in ("left", "both", "qk"), view in ("right", "both", "qk", "pv")
    tile = cuda_matmul(b, m, k, n, left, right, rule)
    if tile:
        return f"inplace{tile}"
    tile = cuda_matmul(b, m, k, n, False, False, rule, left_copied=left and not right)
    return f"copy{tile}" if tile else "copy_scalar"


def main_plain(b, m, k, n):
    return plan(("plain", "none", b, m, k, n))


def view_variant(schedule):
    stages = schedule.split("; ")
    tile = schedule_variant(stages[-1])
    if tile == "scalar":
        return "copy_scalar" if len(stages) > 1 else "inplace_scalar"
    return ("inplace" if len(stages) == 1 else "copy") + tile[len("shared"):]


def mean(xs):
    return statistics.mean(xs)


def spread(xs):
    return abs(xs[0] - xs[1]) / mean(xs)


def main_variant(key, t):
    kind, view, b, m, k, n = key
    return main_plain(b, m, k, n) if kind == "plain" else "default"


def fastest(key, t):
    names = PLAIN if key.kind == "plain" else VIEWS
    timed = [(mean(t[v]), v) for v in names if v in t and not any(math.isnan(x) for x in t[v])]
    return min(timed)


def report_classes(rows):
    classes = defaultdict(list)
    for key, t in rows.items():
        kind, view, b, m, k, n = key
        base = main_variant(key, t)
        best_ms, best = fastest(key, t)
        classes[(kind, view, "2d" if b == 1 else "batched", sized(b, m, k, n))].append(
            (mean(t[base]) / best_ms, best, key))
    print("class | shapes | main / fastest: median, max | fastest variant (count)")
    for c in sorted(classes):
        ratios = sorted(r for r, _, _ in classes[c])
        best = defaultdict(int)
        for _, v, _ in classes[c]:
            best[v] += 1
        tops = ", ".join(f"{v} {n}" for v, n in sorted(best.items(), key=lambda x: -x[1])[:4])
        print(f"{c} | {len(ratios)} | {statistics.median(ratios):.2f}, {ratios[-1]:.2f} | {tops}")


RULES = {
    "aligned": {"aligned": True},
    "left_extents_any": {"left_extents": lambda m, k, n: True},
    "wide_views": {"wide_views": True},
    "left_copy": {"left_copy": True},
    "aligned+left_copy": {"aligned": True, "left_copy": True},
    "batched_views": {"batched_views": True},
    "wide_min_blocks_32": {"wide_min_blocks": 32},
    "wide_min_blocks_24": {"wide_min_blocks": 24},
    "wide_max_padding_1.1": {"wide_max_padding": 1.1},
    "wide_24_padding_1.1": {"wide_min_blocks": 24, "wide_max_padding": 1.1},
    "all": {"aligned": True, "left_copy": True, "wide_views": True},
    "aligned_16384": {"aligned": True, "aligned_min_outputs": 16384},
    "left_copy2": {"left_copy2": True},
    "aligned_16384+left_copy2": {"aligned": True, "aligned_min_outputs": 16384, "left_copy2": True},
    "left_copy2_m32": {"left_copy2": True, "copy_min_m": 32},
    "wide_left_views": {"wide_left_views": True},
    "rule1": {"aligned": True, "aligned_min_outputs": 16384},
    "rule2": {"left_copy3": True, "copy_max_elements": 1 << 21},
    "rule3": {"wide_left_views": True},
    "rules12": {"aligned": True, "aligned_min_outputs": 16384, "left_copy3": True, "copy_max_elements": 1 << 21},
    "rule4": {"batched_views_not_left": True},
    "rules4": {"aligned": True, "aligned_min_outputs": 16384, "left_copy3": True, "copy_max_elements": 1 << 21,
               "wide_left_views": True, "batched_views_not_left": True},
    "rules": {"aligned": True, "aligned_min_outputs": 16384, "left_copy3": True, "copy_max_elements": 1 << 21,
              "wide_left_views": True},
}


def report_rule(name, rule, rows):
    changed = []
    for key, t in rows.items():
        pick = plan(key, rule)
        base = plan(key)
        if pick == base:
            continue
        if any(math.isnan(x) for x in t[pick]):
            sys.exit(f"{name} picks {pick} for {key}, which has no time")
        ratio = mean(t[pick]) / mean(t[base])
        noise = max(spread(t[pick]), spread(t[base]))
        changed.append((ratio, noise, key, base, pick))
    print(f"\nrule {name}: {len(changed)} shapes change")
    if not changed:
        return
    ratios = sorted(r for r, _, _, _, _ in changed)
    print(f"  rule / main {ratios[0]:.2f} to {ratios[-1]:.2f}, median {statistics.median(ratios):.2f}")
    for ratio, noise, key, base, pick in sorted(changed, reverse=True):
        if ratio > 1 - noise:
            print(f"  not a win: {key} {base} -> {pick} {ratio:.3f} (spread {noise:.3f})")


def report_wide(rows):
    groups = defaultdict(list)
    for key, t in rows.items():
        kind, view, b, m, k, n = key
        if kind != "plain" or plan(key) != "shared32":
            continue
        blocks = b * ((m + 31) // 32) * ((n + 31) // 32)
        label = next(f"{lo} to {hi}" for lo, hi in ((17, 23), (24, 31), (32, 47), (48, 96)) if lo <= blocks <= hi)
        groups[label].append(mean(t["shared32"]) / mean(t["shared16"]))
    print("\n32x32 tile blocks | shapes | 32x32 / 16x16: range, median | slower than 16x16 by more than 3%")
    for label in sorted(groups, key=lambda g: int(g.split()[0])):
        r = sorted(groups[label])
        print(f"{label} | {len(r)} | {r[0]:.2f} to {r[-1]:.2f}, {statistics.median(r):.2f} | {sum(x > 1.03 for x in r)}")


def report_rows(rows, reasons):
    print("\nkind view b MxKxN | main | fastest | main / fastest | reason")
    for key in sorted(rows):
        t = rows[key]
        base = main_variant(key, t)
        best_ms, best = fastest(key, t)
        print(f"{key.kind} {key.view} {key.b} {key.m}x{key.k}x{key.n} | {base} {mean(t[base]):.5f} | "
              f"{best} {best_ms:.5f} | {mean(t[base]) / best_ms:.2f} | {reasons[key]}")


def confirm(gpu, rule="rules4"):
    parts = ("below1", "below2", "below3", "beyond", "wideviews", "aligned")
    old, _ = load(gpu, parts)
    new, _ = load(gpu + "-rules", parts, rule)
    if set(old) != set(new):
        sys.exit(f"the main and rules passes time different shapes: {len(set(old) ^ set(new))}")
    changed = []
    for key in old:
        before, after = plan(key), plan(key, RULES[rule])
        if before == after:
            continue
        a = new[key]["default" if key.kind == "views" else after]
        b = old[key]["default" if key.kind == "views" else before]
        changed.append((mean(a) / mean(b), max(spread(a), spread(b)), key))
    ratios = sorted(r for r, _, _ in changed)
    print(f"{gpu}: Default with the rules / main's Default on the {len(changed)} shapes they change: "
          f"{ratios[0]:.2f} to {ratios[-1]:.2f}, median {statistics.median(ratios):.2f}")
    for ratio, noise, key in sorted(changed, reverse=True):
        if ratio > 1 - noise:
            print(f"  not a win: {key} {ratio:.3f} (spread {noise:.3f})")


def check_plans(path, rule_name):
    rule = {} if rule_name == "main" else RULES[rule_name]
    count = 0
    dumped = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            kind = "plain" if r["view"] == "plain" else "views"
            key = Row(kind, "none" if kind == "plain" else r["view"], int(r["b"]), int(r["m"]), int(r["k"]), int(r["n"]))
            dumped.append(key)
            got = (schedule_variant if kind == "plain" else view_variant)(r["default_schedule"])
            if got != plan(key, rule):
                sys.exit(f"{path}: {key} is {got} ({r['default_schedule']}), {rule_name} gives {plan(key, rule)}")
            count += 1
    expected = sorted(key for keys in inventory().values() for key in keys)
    if sorted(dumped) != expected:
        sys.exit(f"{path}: {count} rows, the inventory has {len(expected)} and they differ")
    print(f"{path}: all {count} rows are {rule_name}'s plans")


if __name__ == "__main__":
    if sys.argv[1] == "--confirm":
        confirm(*sys.argv[2:4])
        sys.exit(0)
    if sys.argv[1] == "--check-plans":
        check_plans(sys.argv[2], sys.argv[3])
        sys.exit(0)
    rows, reasons = load(sys.argv[1], sys.argv[2:] or PARTS)
    print(f"{len(rows)} shapes in both passes")
    report_classes(rows)
    for name, rule in RULES.items():
        report_rule(name, rule, rows)
    report_wide(rows)
    report_rows(rows, reasons)
