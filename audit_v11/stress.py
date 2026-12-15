"""Exact minimum number of changed reference rows that erases a paired advantage.
Works on disjoint product, variant text, photograph and condition groups. Each
reference is paid for once, even if it participates in several comparisons.
The program never edits the source labels. No human errors are estimated.
"""

from collections import defaultdict
from itertools import product
from pathlib import Path
import argparse, json
import numpy as np

D = Path(__file__).resolve().parent


def read(f):
    return [json.loads(l) for l in f.read_text(encoding="utf8").splitlines()]


def local(items, old, left, right, alphabet):
    opts = {}
    for labels in product(alphabet, repeat=len(items)):
        cost = sum(int(old[k] != lab) for k, lab in zip(items, labels))
        pos = [k for k, lab in zip(items, labels) if lab == 1]
        neg = [k for k, lab in zip(items, labels) if lab == 0]
        n = len(pos) * len(neg)

        def count(v):
            return sum(v[k] >= 3 for k in pos) * sum(v[k] < 3 for k in neg)

        a, b = count(left), count(right)
        value = (b - a, -n, a, b, labels.count(None))
        if cost not in opts or value < opts[cost]:
            opts[cost] = value
    return opts


def solve(groups, old, left, right, alphabet):
    # Multiplication encodes a lexicographic objective with ties broken toward
    # retaining more comparisons. No assignment can have 'scale' pairs.
    scale = 1 + sum(len(g) ** 2 // 4 for g in groups)
    limit = sum(len(g) for g in groups)
    BIG = 10**14
    dp = np.array([0], dtype=np.int64)
    back = []
    for group in groups:
        if len(group) < 2:
            continue
        opts = local(group, old, left, right, alphabet)
        out = np.full(len(dp) + len(group), BIG, dtype=np.int64)
        link = np.zeros(len(out), dtype=np.int16)
        for c, (diff, neg_n, *_) in opts.items():
            cand = dp + diff * scale + neg_n
            view = out[c : c + len(dp)]
            better = cand < view
            view[better] = cand[better]
            link[c : c + len(dp)][better] = c
        dp = out
        back.append((link, opts))

    # Negative packed cost means nonpositive gap with a nonempty denominator.
    def witness(budget):
        result = [0] * 5
        remaining = budget
        for link, opts in reversed(back):
            c = int(link[remaining])
            remaining -= c
            for i, v in enumerate(opts[c]):
                result[i] += v
        diff, neg_n, a, b, drops = result
        assert remaining == 0 and b - a == diff and dp[budget] == scale * diff + neg_n
        return dict(
            edits=int(budget), pairs=-neg_n, left=a, right=b, diff=diff, dropped=drops
        )

    hits = np.flatnonzero(dp < 0)
    t = int(hits[0]) if hits.size else None
    result = dict(eligible_rows=limit, original=witness(0), minimum=t)
    if t is not None:
        result["at_boundary"] = witness(t)
        if t:
            result["best_below"] = witness(int(np.argmin(dp[:t])))
            assert (
                result["best_below"]["diff"] > 0 or result["best_below"]["pairs"] == 0
            )
    result["budgets"] = {
        str(n): witness(int(np.argmin(dp[: n + 1])))
        for n in (1, 5, 10, 25, 50, 100, 150, 200)
    }
    return result


def test():
    rng = np.random.default_rng(15)
    for it in range(24):
        keys = range(6)
        groups = [[0, 1, 2], [3, 4], [5]]
        y = {i: int(rng.integers(2)) for i in keys}
        a = {i: int(rng.integers(5)) for i in keys}
        b = {i: int(rng.integers(5)) for i in keys}
        for alpha in [(0, 1), (0, 1, None)]:
            z = solve(groups, y, a, b, alpha)
            best = None
            for v in product(alpha, repeat=len(y)):
                pp = [
                    (i, j)
                    for g in groups
                    for i in g
                    for j in g
                    if v[i] == 1 and v[j] == 0
                ]
                if not pp:
                    continue
                gap = sum(int(b[i] >= 3 > b[j]) - int(a[i] >= 3 > a[j]) for i, j in pp)
                if gap <= 0:
                    c = sum(y[i] != v[i] for i in keys)
                    best = c if best == None else min(best, c)
            assert best == z["minimum"], (it, best, z)
    print("Passed 48 exhaustive checks.")


def compute(data, archive, inputs):
    x = {r["id"]: r for r in read(data / "inputs.jsonl")}
    y = {r["id"]: r for r in read(data / "references.jsonl") if r["task"] == "single"}
    old = {i: v["label"] for i, v in y.items()}
    grouped = defaultdict(list)
    for i, v in y.items():
        grouped[
            v["product"], x[i]["image"], x[i]["product_text"], v["category"]
        ].append(i)
    assert len(grouped) == 1107 and max(map(len, grouped.values())) == 6
    expected = {
        (r["a"], r["b"]) for r in read(data / "pairs.jsonl") if r["kind"] == "request"
    }
    assert expected == {
        (i, j) for g in grouped.values() for i in g for j in g if old[i] > old[j]
    }
    hist = json.loads((archive / "records.json").read_text())["records"]
    results = {}
    for name in [
        "tuned-archive",
        "tuned-full",
        "qwen-full",
        "internvl-full",
        "qwen-short",
        "internvl-short",
    ]:
        if name == "tuned-archive":

            def value(i, m):
                return hist[int(i[2:]) - 1]["checkpoint-247"][m]

            a = {i: value(i, "txt") for i in y}
            b = {i: value(i, "img") for i in y}
        else:
            if not (inputs / (name + ".jsonl")).is_file():
                continue
            r = read(inputs / (name + ".jsonl"))
            a = {j["id"]: j["unfenced"] for j in r if j["mode"] == "text"}
            b = {j["id"]: j["unfenced"] for j in r if j["mode"] == "last"}
        groups = [
            [i for i in ids if a[i] != None and b[i] != None]
            for ids in grouped.values()
        ]
        out = {
            k: solve(groups, old, a, b, alpha)
            for k, alpha in [("flip", [0, 1]), ("flip_or_exclude", [0, 1, None])]
        }
        results[name] = out
        print(
            name,
            out["flip"]["original"],
            out["flip"]["minimum"],
            out["flip_or_exclude"]["minimum"],
            out["flip_or_exclude"].get("best_below"),
        )
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=D.parents[1] / "CardShift-CN-data")
    ap.add_argument("--archive", type=Path, default=D.parent / "archive")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    test()
    result = compute(a.data, a.archive, D / "inputs")
    a.out.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
