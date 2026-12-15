"""Audit CardShift-CN v1.0.0. Operates on de-identified first replies only."""

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import json, argparse, re, hashlib
import numpy as np

D = Path(__file__).resolve().parent
SEED = 20261212
MODES = ("text", "first", "last")
ARMS = ("qwen-full", "qwen-short", "internvl-full", "internvl-short", "tuned-full")


def read(p):
    return [json.loads(s) for s in p.read_text(encoding="utf8").splitlines()]


def index(p):
    return {v["id"]: v for v in read(p)}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@lru_cache(maxsize=5)
def draws(n):
    return np.random.default_rng(SEED).integers(n, size=(2000, n), dtype=np.int32)


def boot(z):
    data = defaultdict(list)
    for k, x in z:
        data[k].append(x)
    n = len(data)
    if not n:
        return dict(n=0, clusters=0, mean=None, ci=None)
    a = np.array([sum(data[k]) for k in sorted(data)], float)
    b = np.array([len(data[k]) for k in sorted(data)])
    u = draws(n)
    est = a[u].sum(axis=1) / b[u].sum(axis=1)
    return dict(
        n=int(b.sum()),
        clusters=n,
        mean=float(a.sum() / b.sum()),
        ci=np.quantile(est, [0.025, 0.975]).tolist(),
    )


def rate(a, n):
    return a / n if n else None


def summary(ids, y, s):
    ok = [i for i in ids if s[i] != None]
    p = sum(y[i]["label"] for i in ok)
    n = len(ok) - p
    tp = sum(s[i] >= 3 and y[i]["label"] == 1 for i in ok)
    tn = sum(s[i] < 3 and y[i]["label"] == 0 for i in ok)
    return dict(
        planned=len(ids),
        valid=len(ok),
        correct=tp + tn,
        tp=tp,
        tn=tn,
        p=p,
        n=n,
        coverage=rate(len(ok), len(ids)),
        end_to_end=rate(tp + tn, len(ids)),
        parsed=rate(tp + tn, len(ok)),
        sensitivity=rate(tp, p),
        specificity=rate(tn, n),
    )


def paired(ids, y, cl, a, b):
    keep = [k for k in ids if a[k] != None and b[k] != None]
    va = summary(keep, y, a)
    vb = summary(keep, y, b)

    def delta(k, p):
        return int(p[k] != None and int(p[k] >= 3) == y[k]["label"])

    return dict(
        common=len(keep),
        a=va,
        b=vb,
        all=boot((cl[k], delta(k, b) - delta(k, a)) for k in ids),
        matched=boot((cl[k], delta(k, b) - delta(k, a)) for k in keep),
        flips=sum((a[i] >= 3) != (b[i] >= 3) for i in keep),
    )


def joint(pairs, cl, a, b):
    out = []
    for i, j in pairs:
        if any(s[t] == None for s in (a, b) for t in (i, j)):
            continue
        block = [cl[i]]
        for s in a, b:
            block.extend(
                [int(s[i] >= 3 and s[j] < 3), int(s[i] > s[j]), int(s[i] == s[j])]
            )
        out.append(block)
    aa, bb = [
        dict(
            joint=sum(z[i] for z in out),
            strict_order=sum(z[i + 1] for z in out),
            ties=sum(z[i + 2] for z in out),
        )
        for i in (1, 4)
    ]
    return dict(
        planned=len(pairs),
        used=len(out),
        a=aa,
        b=bb,
        diff=boot((v[0], v[4] - v[1]) for v in out),
        order_diff=boot((v[0], v[5] - v[2]) for v in out),
    )


def same_request(sets, y, a, b):
    # Require common valid scores on all observed candidates, irrespective of empty positions.
    records = []
    for row in sets:
        ids = [i for i in row["items"] if i]
        if len({y[i]["label"] for i in ids}) != 2:
            continue
        ij = [(i, j) for i in ids for j in ids if y[i]["label"] > y[j]["label"]]
        if any(s[i] == None for i in ids for s in (a, b)):
            continue

        def one(s):
            return [
                sum(f(s[i], s[j]) for i, j in ij) / len(ij)
                for f in (
                    lambda x, y: x >= 3 > y,
                    lambda x, y: x > y,
                    lambda x, y: x == y,
                )
            ]

        records.append([row["group"], len(ij), *one(a), *one(b)])
    result = {"queries": len(records), "pairs": sum(v[1] for v in records)}
    for j, key in enumerate(["joint", "strict_order", "ties"]):
        result[key] = dict(
            a=rate(sum(v[2 + j] for v in records), len(records)),
            b=rate(sum(v[5 + j] for v in records), len(records)),
            diff=boot((v[0], v[j + 5] - v[j + 2]) for v in records),
        )
    return result


def compute(root, raw=D / "inputs"):
    x = index(root / "inputs.jsonl")
    y = index(root / "references.jsonl")
    pools = read(root / "lists.jsonl")
    pairs = read(root / "pairs.jsonl")
    q = index(raw / "oof.jsonl")
    split = json.loads((raw / "split.json").read_text())
    assert len(y) == 3280 and set(split) == set(y)
    ids = [k for k in y if y[k]["task"] == "single"]
    rec = [k for k in y if y[k]["task"] == "recall"]
    assert len(ids) == 1829 and len(rec) == 1451 and set(ids) == set(q)
    cl = {i: y[i]["product"] for i in ids}
    cl.update({i: r["group"] for r in pools for i in r["items"] if i})
    assert set(cl) == set(y)
    scopes = {
        "cards": ids,
        "candidates": rec,
        "other_cards": [k for k in ids if split[k] == "transfer"],
        "other_candidates": [k for k in rec if split[k] == "transfer"],
        "development": [k for k in ids if split[k] == "diagnostic"],
    }
    pp = [(t["a"], t["b"]) for t in pairs if t["kind"] == "request"]
    assert len(pp) == 726 and all(
        y[i]["label"] == 1
        and y[j]["label"] == 0
        and x[i]["product_text"] == x[j]["product_text"]
        and split[i] == split[j]
        and q[i]["fold"] == q[j]["fold"]
        for i, j in pp
    )
    # Literal strings only. They include lexicalized attributes, e.g. sleeveless.
    cue = lambda k: bool(re.search(r"没有|不要|不带|不含|无", x[k]["query"]))
    nums = lambda k: bool(re.search(r"[0-9一二两三四五六七八九十]", x[k]["query"]))
    ps = {
        "all": pp,
        "one_char": [(t["a"], t["b"]) for t in pairs if t.get("single_char")],
        "other_products": [(i, j) for i, j in pp if split[i] == "transfer"],
        "aligned": [(i, j) for i, j in pp if q[i]["request"] > q[j]["request"]],
        "nonpositive_margin": [
            (i, j) for i, j in pp if q[i]["request"] <= q[j]["request"]
        ],
        "no_marker": [(i, j) for i, j in pp if not (cue(i) or cue(j))],
        "same_marker_status": [(i, j) for i, j in pp if cue(i) == cue(j)],
        "number": [(i, j) for i, j in pp if nums(i) or nums(j)],
        "attribute": [(i, j) for i, j in pp if y[i]["category"] == "attribute"],
        "neither_accept": [
            (i, j) for i, j in pp if max(q[i]["request"], q[j]["request"]) <= 0.5
        ],
    }
    cueinfo = {
        t: Counter(str(y[k]["label"]) for k in ids if t in x[k]["query"])
        for t in ["没有", "无", "不带"]
    }
    result = {
        "lexical": {"markers": cueinfo, "counts": {k: len(v) for k, v in ps.items()}},
        "runs": {},
        "prompt": {},
        "order_common": {},
    }
    scores = {}
    for arm in ARMS:
        entries = read(raw / (arm + ".jsonl"))
        assert len(entries) == 3 * len(y) and all(
            set(r) == {"id", "mode", "strict", "unfenced", "visual_tokens"}
            for r in entries
        )
        for r in entries:
            assert r["mode"] in MODES and (r["visual_tokens"] > 0) == (
                r["mode"] != "text"
            )
            assert all(
                r[k] is None or type(r[k]) is int and r[k] in range(5)
                for k in ("strict", "unfenced")
            )
            assert r["strict"] == None or r["strict"] == r["unfenced"]
        result["runs"][arm] = {}
        for parser in ("strict", "unfenced"):
            S = {
                m: {r["id"]: r[parser] for r in entries if r["mode"] == m}
                for m in MODES
            }
            assert all(set(s) == set(y) for s in S.values())
            scores[arm, parser] = S
            cur = {"absolute": {}, "matched": {}}
            for key, z in scopes.items():
                cur["absolute"][key] = {m: summary(z, y, s) for m, s in S.items()}
            for left, right in [("text", "last"), ("text", "first"), ("first", "last")]:
                a, b = S[left], S[right]
                obj = {
                    "accuracy": {k: paired(z, y, cl, a, b) for k, z in scopes.items()}
                }
                obj["pairs"] = {k: joint(p, cl, a, b) for k, p in ps.items()}
                obj["same_request"] = same_request(pools, y, a, b)
                obj["same_request_complete"] = same_request(
                    [v for v in pools if None not in v["items"]], y, a, b
                )
                cur["matched"][right + "_minus_" + left] = obj
            result["runs"][arm][parser] = cur
    for arm in ("qwen", "internvl"):
        for parser in ("strict", "unfenced"):
            short = scores[arm + "-short", parser]
            full = scores[arm + "-full", parser]
            out = {}
            for m in MODES:
                out[m] = {
                    n: paired(zz, y, cl, full[m], short[m]) for n, zz in scopes.items()
                }
                out[m]["pairs"] = {
                    k: joint(ps[k], cl, full[m], short[m])
                    for k in ["all", "other_products"]
                }
            result["prompt"][arm + "-" + parser] = out
    for scope in ("other_cards", "cards", "candidates"):
        SS = {name: scores[name, "unfenced"] for name in ARMS if name.endswith("full")}
        valid = [
            k
            for k in scopes[scope]
            if all(s[m][k] != None for s in SS.values() for m in ("first", "last"))
        ]
        result["order_common"][scope] = {
            name: paired(valid, y, cl, s["first"], s["last"]) for name, s in SS.items()
        }
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=D.parents[1] / "CardShift-CN-data")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report = compute(args.data)
    args.out.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print(report["lexical"])
