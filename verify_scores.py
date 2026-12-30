"""Verify the supplement directly from the distributed CSV files using only standard Python."""

from pathlib import Path
import csv, math, collections

if not __debug__:
    raise RuntimeError("Run without -O to enable verification.")
R = Path(__file__).resolve().parent
from zipfile import ZipFile
from io import StringIO
from functools import lru_cache


@lru_cache(maxsize=None)
def get(name):
    with ZipFile(R / "scores.zip") as archive:
        text = archive.read("tables/" + name + ".csv").decode("utf-8-sig")
    return list(csv.DictReader(StringIO(text)))


def check(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-9, rel_tol=1e-10), (a, b)


def key(r):
    return r["period"], r["model"], r["hours"], r["sample"], r["method"]


g = collections.defaultdict(list)
for r in get("by_site"):
    g[key(r)].append(r)
totals = collections.Counter()
for r in get("primary_pairs"):
    i = key(r)
    comp, full = g[i], g[i[:-1] + ("ABC",)]
    assert len(full) == len(comp) == (9 if r["period"] == "PVOD" else 1)
    assert sorted((a["site"], a["n"]) for a in full) == sorted(
        (a["site"], a["n"]) for a in comp
    )
    for k in ["mse", "mae"]:
        for prefix, v in [("", comp), ("ours_", full)]:
            check(sum(float(e[k]) for e in v) / len(v), r[prefix + k])
        check(100 * (1 - float(r["ours_" + k]) / float(r[k])), r[k + "_reduction"])
    both = all(float(r[k]) > float(r["ours_" + k]) for k in ("mse", "mae"))
    assert str(both) == r["both"]
    if r["sample"] == "original":
        totals[r["method"]] += both
assert totals == dict(
    mean=67,
    no_overlap=67,
    online=70,
    online_solar=66,
    raw=72,
    ridge_power=72,
    ridge_rad=72,
    trees_power=72,
    trees_rad=72,
)
for r in get("wins_by_horizon"):
    z = [
        a
        for a in get("primary_pairs")
        if a["sample"] == "original"
        and all(a[t] == r[t] for t in ("period", "hours", "method"))
    ]
    assert len(z) == 6 and int(r["joint"]) == sum(a["both"] == "True" for a in z)
    for k in ("mse", "mae"):
        assert int(r[k + "_wins"]) == sum(float(a[k + "_reduction"]) > 0 for a in z)
assert len(get("seed_comparison")) == 18 and all(
    r["both"] == "True" for r in get("seed_comparison")
)
for r in get("update_coefficients"):
    assert int(r["last_label"]) < int(r["dev_start"])
    if r["variant"] == "original":
        check(r["recovery_error"], 0)
x = [r for r in get("transfer_SAT") if r["source"] == "Q2"]
assert len(x) == 18
for k, n in [("mse", 17), ("mae", 18)]:
    assert sum(float(a[k]) < float(a["raw_" + k]) for a in x) == n
    assert all(float(a[k]) > float(a["local_" + k]) for a in x)
print(
    "Checks passed. Joint improvements by comparison across four unfiltered periods",
    dict(totals),
)
