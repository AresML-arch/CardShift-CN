"""Score a custom model from ID-keyed predictions without loading any private field."""

from collections import Counter, defaultdict
from .dataset import load, lines, require, MODES
from .contract import lexical
from archive.replay import compare, joint, rank, summary


def submissions(path, keys):
    preds = {}
    status = Counter()
    for line, row in enumerate(lines(path), 1):
        k, m = row["id"], row["mode"]
        require(
            k in keys and m in MODES, f"Unexpected ID or condition on prediction {line}"
        )
        require((k, m) not in preds, f"Duplicate prediction for {k}/{m}")
        require("score" in row, f"Missing score on prediction {line}")
        s = row["score"]
        require(
            s is None or type(s) is int and 0 <= s <= 4,
            f"Expected integer 0..4 or null for {k}/{m}",
        )
        preds[k, m] = s
        status["failed" if s is None else "valid"] += 1
    status["missing"] = len(keys) * len(MODES) - len(preds)
    require(preds, "Supply at least one prediction")
    return preds, dict(status)


def rates(v):
    def frac(n, d):
        return n / d if d else None

    return dict(
        v,
        accuracy=frac(v["correct"], v["n"]),
        recall=frac(v["tp"], v["positive"]),
        specificity=frac(v["tn"], v["negative"]),
        coverage=frac(v["n"], v["planned"]),
        end_to_end=frac(v["correct"], v["planned"]),
    )


def accuracy(rows, mode):
    return rates(summary(rows, [r["model"][mode] for r in rows]))


def paired(rows, left, right):
    p = compare(rows, "model", left, right)
    for k in (left, right):
        p[k] = rates(p[k])
    return p


def score(root, path):
    x, y, pairs, pools, meta = load(root)
    scores, status = submissions(path, x)
    ids = {k: n for n, k in enumerate(y)}
    alt = {p["a"]: p["b"] for p in pairs if p["kind"] == "frame"}
    a = []
    for key, r in y.items():
        fields = x[key]["product_text"].split("\n")
        vals = {m: scores.get((key, m)) for m in MODES}
        vals.update(
            {
                "frame_" + m: scores.get((alt[key], m)) if key in alt else None
                for m in MODES
            }
        )
        a.append(
            dict(
                y=r["label"],
                task=r["task"],
                product=r.get("product") if r["task"] == "single" else None,
                cond=r.get("category"),
                pilot=r.get("pilot"),
                pilot_product=r.get("pilot_product"),
                model=vals,
                lex=lexical(
                    x[key]["query"],
                    fields[0].removeprefix("商品标题："),
                    fields[1].removeprefix("型号："),
                ),
            )
        )
    groups = []
    for q in pools:
        group = [ids[t] if t else None for t in q["items"]]
        for i in group:
            if i is None:
                continue
            a[i]["qid"] = q["group"]
            del a[i]["product"]
        groups.append(group)
    cards = [r for r in a if r["task"] == "single"]
    splits = {
        "single": cards,
        "recall": [r for r in a if r["task"] == "recall"],
        "discovery": [r for r in cards if r["pilot"]],
        "outside_pilot": [r for r in cards if not r["pilot"]],
        "outside_pilot_products": [r for r in cards if not r["pilot_product"]],
    }
    for c in sorted({r["cond"] for r in cards}):
        splits["category/" + c] = [r for r in cards if r["cond"] == c]
    report = dict(
        data_version=meta["release"],
        coverage=status,
        absolute={},
        matched={},
        ranking={},
    )
    for name, rs in splits.items():
        report["absolute"][name] = {m: accuracy(rs, m) for m in MODES}
    tests = defaultdict(list)
    for p in pairs:
        kind = p["kind"]
        link = ids[p["a"]], ids[p["b"]] if kind != "frame" else ids[p["a"]]
        tests[kind].append(link)
        if p.get("single_char"):
            tests["one_character"].append(link)
    for left, right in [
        ("text", "image_last"),
        ("image_first", "image_last"),
        ("text", "image_first"),
    ]:
        label = right + "_minus_" + left
        A = [
            dict(
                r,
                audit={
                    "txt": r["model"][left],
                    "img": r["model"][right],
                    "frame_txt": r["model"]["frame_" + left],
                    "frame_img": r["model"]["frame_" + right],
                },
            )
            for r in a
        ]
        report["matched"][label] = dict(
            arms={"txt": left, "img": right},
            accuracy={name: paired(rs, left, right) for name, rs in splits.items()},
            pairs={
                name: joint(A, pp, "audit", name == "frame")
                for name, pp in tests.items()
            },
            lists={
                n: rank(A, groups, "audit", mixed=(n == "mixed"))
                for n in ("eligible", "mixed")
            },
        )
    # A single arm can be scored without manufacturing a comparator.
    for mode in MODES:
        A = [
            dict(
                r,
                only={
                    "txt": r["model"][mode],
                    "img": r["model"][mode],
                    "frame_txt": r["model"]["frame_" + mode],
                    "frame_img": r["model"]["frame_" + mode],
                },
            )
            for r in a
        ]
        rp = {}
        for name, pp in tests.items():
            v = joint(A, pp, "only", name == "frame")
            rp[name] = dict(eligible=v["n"], planned=v["planned"], **v["txt"])
        ranks = {}
        for k in ("eligible", "mixed"):
            v = rank(A, groups, "only", mixed=k == "mixed")
            ranks[k] = dict(
                queries=v["txt"]["n"],
                ndcg=v["txt"],
                original=v["original"],
                lexical=v["lex"],
            )
        report["ranking"][mode] = dict(lists=ranks, pairs=rp)
    return report
