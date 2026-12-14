"""Offline, score-only replay. Python 3.9+, NumPy 1.24+. No network or external assets."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import numpy as np

SEED, REPS = 20261212, 2000


@lru_cache(maxsize=6)
def draw(k):
    return np.random.default_rng(SEED).integers(k, size=(REPS, k))


def boot(pairs):
    by = defaultdict(list)
    for key, x in pairs:
        by[key].append(float(x))
    k = len(by)
    if not k:
        return dict(n=0, k=0, mean=None, ci=None)
    sums = np.array([sum(by[q]) for q in sorted(by)])
    weights = np.array([len(by[q]) for q in sorted(by)])
    idx = draw(k)
    b = sums[idx].sum(1) / weights[idx].sum(1)
    return dict(
        n=int(sum(weights)),
        k=k,
        mean=float(sums.sum() / weights.sum()),
        ci=np.quantile(b, [0.025, 0.975]).tolist(),
    )


def summary(records, scores, truth="y", cut=3):
    valid = [(r, s) for r, s in zip(records, scores) if s is not None]
    counts = Counter((r[truth], int(s >= cut)) for r, s in valid)
    tp, tn, fp, fn = counts[1, 1], counts[0, 0], counts[0, 1], counts[1, 0]
    return dict(
        n=len(valid),
        planned=len(records),
        positive=tp + fn,
        negative=tn + fp,
        correct=tp + tn,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        accepted=tp + fp,
        histogram=[sum(s == k for r, s in valid) for k in range(5)],
    )


def compare(R, m, left="txt", right="img", truth="y"):
    scores = lambda r, k: r["prior_image"] if k == "prior_image" else r[m][k]
    keep = [r for r in R if all(scores(r, k) is not None for k in [left, right])]
    out = dict(
        planned=len(R),
        n=len(keep),
        flips=sum((scores(r, left) >= 3) != (scores(r, right) >= 3) for r in keep),
    )
    for k in left, right:
        out[k] = summary(keep, [scores(r, k) for r in keep], truth)
    for cls, y in [("overall", None), ("positive", 1), ("negative", 0)]:
        out[cls] = boot(
            (
                r["product"] if "product" in r else r["qid"],
                int((scores(r, right) >= 3) == r[truth])
                - int((scores(r, left) >= 3) == r[truth]),
            )
            for r in keep
            if y is None or r[truth] == y
        )
    return out


def joint(records, pairs, m, frame=False):
    out = {"planned": len(pairs)}
    pairs_ok = []
    for i, j in pairs:
        a, b = records[i], records[j]
        if any(
            a[m][k] is None or b[m][("frame_" if frame else "") + k] is None
            for k in ("txt", "img")
        ):
            continue
        assert (a["y"] == b["y"]) == frame
        pairs_ok.append((a, b))
    out["n"] = len(pairs_ok)
    values = {}
    for mode in ("txt", "img"):
        stats = Counter()
        obs = []
        strata = defaultdict(list)
        for a, b in pairs_ok:
            x = a[m][mode] >= 3
            y = b[m][("frame_" if frame else "") + mode] >= 3
            ca = int(x == a["y"])
            cb = int(y == b["y"])
            stats.update(
                first=ca,
                second=cb,
                joint=ca * cb,
                both_wrong=(1 - ca) * (1 - cb),
                same=int(x == y),
                both_accept=int(x and y),
                both_reject=int(not x and not y),
            )
            obs.append((a["product"], ca * cb))
            strata[a["cond"]].append((ca, cb))
        stats["endpoint_correct"] = stats["first"] + stats["second"]
        result = dict(stats)
        result["interval"] = boot(obs)
        # Expected joint count after randomly re-pairing second sides within condition.
        if not frame:
            result["repaired_expected_count"] = sum(
                sum(x for x, y in pts) * sum(y for x, y in pts) / len(pts)
                for pts in strata.values()
            )
        values[mode] = obs
        out[mode] = result
    out["diff"] = boot(
        (k, b - a) for (k, a), (l, b) in zip(values["txt"], values["img"]) if k == l
    )
    if not frame:
        per_product = defaultdict(list)
        for (k, a), (l, b) in zip(values["txt"], values["img"]):
            assert k == l
            per_product[k].append((a, b))
        means = {k: np.mean(v, axis=0) for k, v in per_product.items()}
        out["product_macro"] = {
            "txt": boot((k, x) for k, (x, y) in means.items()),
            "img": boot((k, y) for k, (x, y) in means.items()),
            "diff": boot((k, y - x) for k, (x, y) in means.items()),
        }
    return out


def discounted(ids, truth):
    return sum(truth[i] / math.log2(j + 2) for j, i in enumerate(ids))


def rank(records, groups, m, truth="y", mixed=False, omit=None):
    scores = []
    cl = Counter()
    for q, ids in enumerate(groups):
        if None in ids:
            cl["incomplete"] += 1
            continue
        rr = [records[i] for i in ids]
        if omit and any(r[omit] for r in rr):
            cl["screened"] += 1
            continue
        y = {i: records[i][truth] for i in ids}
        if not any(y.values()):
            cl["all_negative"] += 1
            continue
        cl["eligible"] += 1
        if all(y.values()):
            cl["all_positive"] += 1
            if mixed:
                continue
        else:
            cl["mixed"] += 1
        if any(r[m][z] is None for r in rr for z in ("txt", "img")):
            cl["invalid"] += 1
            continue
        o = {"original": ids, "lex": sorted(ids, key=lambda i: -records[i]["lex"])}
        for mode in ("txt", "img"):
            o[mode] = sorted(ids, key=lambda i: -records[i][m][mode])
        denom = discounted(sorted(ids, key=lambda i: -y[i]), y)
        gains = {z: discounted(order, y) / denom for z, order in o.items()}
        scores.append((q, gains))
        same = o["txt"] == o["img"]
        d = gains["img"] - gains["txt"]
        cl["new_order"] += int(not same)
        cl["improved" if d > 1e-12 else "worse" if d < -1e-12 else "equal"] += 1
        changes = sum((r[m]["txt"] >= 3) != (r[m]["img"] >= 3) for r in rr)
        cl["binary_change"] += int(changes > 0)
        cl["changed_but_equal"] += int(changes > 0 and abs(d) < 1e-12)
        cl["lost_top"] += int(y[o["txt"][0]] > y[o["img"][0]])
        cl["gained_top"] += int(y[o["txt"][0]] < y[o["img"][0]])
    return dict(
        counts=cl,
        **{
            z: boot((i, row[z]) for i, row in scores)
            for z in ["original", "lex", "txt", "img"]
        },
        diff=boot((i, row["img"] - row["txt"]) for i, row in scores),
        vs_lex=boot((i, row["img"] - row["lex"]) for i, row in scores),
    )


def compute(data):
    a = data["records"]
    pools = data["lists"]
    for q, row in enumerate(pools):
        for i in row:
            if i is not None:
                assert a[i]["task"] == "recall" and "qid" not in a[i]
                a[i]["qid"] = q
    assert all(r["y"] in (0, 1) for r in a)
    result = {}
    cards = [r for r in a if r["task"] == "single"]
    cands = [r for r in a if r["task"] == "recall"]
    drop = {
        q for q, p in enumerate(pools) if any(a[i]["flag"] for i in p if i is not None)
    }
    single = [(i, j) for i, j, x in data["contrasts"] if x]
    controls = {
        "with_history": [(i, j) for i, j, x in data["contrasts"]],
        "one_character": single,
        "without_print_hint": [(i, j) for i, j in single if "print_hint" not in a[i]],
        "image": data["swaps"],
    }
    controls["source_agreement"] = [
        (i, j)
        for i, j, x in data["contrasts"]
        if a[i]["history"] == a[j]["history"] == "agreed_same"
    ]
    controls.update(
        {
            "class_" + c: [(i, j) for i, j, x in data["contrasts"] if a[i]["cond"] == c]
            for c in sorted({r["cond"] for r in cards})
        }
    )
    for m in data["models"]:
        panels = {key: joint(a, v, m) for key, v in controls.items()}
        frame = [(i, i) for i, r in enumerate(a) if "frame_img" in r[m]]
        if frame:
            panels["frame"] = joint(a, frame, m, True)
        subsets = {
            "single": cards,
            "recall": cands,
            "recall_screen": [r for r in cands if r["qid"] not in drop],
        }
        for field in ["src", "cond", "history"]:
            for value in sorted({r[field] for r in cards}):
                subsets[field + "/" + value] = [r for r in cards if r[field] == value]
        scores = {k: compare(v, m) for k, v in subsets.items()}
        scores["pre_labels"] = compare(cands, m, truth="pre")
        absolute = {
            k: {z: summary(v, [r[m][z] for r in v]) for z in ("txt", "img")}
            for k, v in subsets.items()
        }
        thresholds = {
            mode: {
                str(c): summary(cards, [r[m][mode] for r in cards], cut=c)
                for c in range(1, 5)
            }
            for mode in ("txt", "img")
        }
        repeat = {}
        for x, y in [
            ("img", "plain"),
            ("plain", "lf"),
            ("plain", "space"),
            ("img", "frame_img"),
            ("txt", "frame_txt"),
            ("img", "prompt_img"),
            ("txt", "prompt_txt"),
            ("img", "unfenced_first_img"),
            ("txt", "unfenced_first_txt"),
            ("img", "strict_first_img"),
            ("txt", "strict_first_txt"),
            ("suffix", "prefix"),
            ("suffix", "prefix_trim"),
            ("prior_image", "suffix"),
            ("prior_image", "prefix"),
            ("prior_image", "prefix_trim"),
        ]:
            items = [r for r in cards if y in r[m]]
            if x == "prior_image" and m != "checkpoint-247":
                continue
            if y in ("suffix", "prefix", "prefix_trim"):
                items = [r for r in items if "frame_img" in r[m]]
            if items:
                repeat[y if x != "prior_image" else x + "_" + y] = compare(
                    items, m, x, y
                )
        if m == "checkpoint-247":
            repeat["prior"] = compare(cards, m, "prior_image", "img")
            if all("suffix" in r[m] for r in a):
                pilot_products = {r["product"] for r in cards if "frame_img" in r[m]}
                for label, subset in [
                    ("rest", [r for r in cards if "frame_img" not in r[m]]),
                    (
                        "new_products",
                        [r for r in cards if r["product"] not in pilot_products],
                    ),
                    ("recall", cands),
                ]:
                    repeat["rep_" + label] = compare(subset, m, "prefix_trim", "suffix")
                    repeat["img_first_vs_text_" + label] = compare(
                        subset, m, "txt", "prefix_trim"
                    )
                    if label != "recall":
                        repeat["vs_old_" + label] = compare(
                            subset, m, "prior_image", "prefix_trim"
                        )
                placement = [
                    dict(r, placement=dict(txt=r[m]["prefix_trim"], img=r[m]["suffix"]))
                    for r in a
                ]
                for key in ["one_character", "with_history", "image"]:
                    panels["position_" + key] = joint(
                        placement, controls[key], "placement"
                    )
                repeat["rankings"] = rank(placement, groups=pools, m="placement")
        for name, matched in [
            ("other_prefix", "prefix_trim"),
            ("other_suffix", "suffix"),
        ]:
            kept = [
                r
                for r in cards
                if name in r[m] and r[m][matched] != None and r[m][name] != None
            ]
            if kept:
                diff = [
                    (r["product"], int((r[m][name] >= 3) != (r[m][matched] >= 3)))
                    for r in kept
                ]
                repeat[name] = dict(
                    common=len(kept), flips=sum(v for _, v in diff), rate=boot(diff)
                )
        common = [
            r
            for r in cards
            if all(
                r[m].get(z) != None
                for z in ("other_prefix", "other_suffix", "prefix_trim", "suffix")
            )
        ]
        if common:

            def flip(r, first):
                x, y = (
                    ("other_prefix", "prefix_trim")
                    if first
                    else ("other_suffix", "suffix")
                )
                return int((r[m][x] >= 3) != (r[m][y] >= 3))

            repeat["mismatch_common"] = dict(
                image_first=sum(flip(r, True) for r in common),
                image_last=sum(flip(r, False) for r in common),
                difference=boot(
                    (r["product"], flip(r, False) - flip(r, True)) for r in common
                ),
            )
        intervention_coverage = {
            k: summary(
                [r for r in cards if k in r[m] and "frame_img" in r[m]],
                [r[m][k] for r in cards if k in r[m] and "frame_img" in r[m]],
            )
            for k in sorted(
                set().union(*(set(r[m]) for r in cards))
                - {"txt", "img", "other_suffix", "other_prefix"}
            )
        }
        result[m] = dict(
            interventions=intervention_coverage,
            contrasts=panels,
            summary=scores,
            absolute=absolute,
            thresholds=thresholds,
            checks=repeat,
            rankings={
                k: rank(a, pools, m, **kv)
                for k, kv in [
                    ("all", {}),
                    ("mixed", dict(mixed=True)),
                    ("screen", dict(omit="flag")),
                    ("exact", dict(omit="exact")),
                    ("before", dict(truth="pre")),
                    ("before_mixed", dict(truth="pre", mixed=True)),
                ]
            },
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "data", nargs="?", type=Path, default=Path(__file__).with_name("records.json")
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = compute(json.loads(args.data.read_text()))
    s = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(s)
    else:
        print(s, end="")
