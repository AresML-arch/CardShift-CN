"""Compare historical and release measurements on the identical screened records."""

import json
from collections import Counter
from hashlib import sha256
from archive.replay import compare, joint, rank
from .dataset import ROOT, load, lines, require, MODES
from .metrics import submissions


def release_checks(data, name):
    x, y, links, lists, manifest = load(data)
    old = json.loads((ROOT / "archive/records.json").read_text())["records"]
    mode_map = {"txt": "text", "img": "image_last"}
    if name != "checkpoint-247":
        path = ROOT / "scores" / (name + ".jsonl")
        fresh, counts = submissions(path, x)
        require(counts["missing"] == 0, "An ID is missing")
    out = {"model": name, "version": manifest["release"]}
    ids = {s: i for i, s in enumerate(y)}
    groups = [[ids.get(i) for i in row["items"]] for row in lists]
    qids = {k: row["group"] for row in lists for k in row["items"] if k}
    rows = []
    for k, v in y.items():
        base = old[int(k[2:]) - 1]
        require(base["task"] == v["task"] and base["y"] == v["label"], k)
        r = dict(
            y=v["label"], task=v["task"], lex=base["lex"], archive=base[name], prompt={}
        )
        if r["task"] == "single":
            require(
                v["product"] == "G%04d" % (base["product"] + 1)
                and v["category"] == base["cond"],
                k,
            )
            r.update(product=v["product"], cond=v["category"])
        else:
            r["qid"] = qids[k]
        if name != "checkpoint-247":
            for src, mode in mode_map.items():
                r["prompt"][mode] = {"old": base[name][src], "new": fresh[k, mode]}
        rows.append(r)
    pa = [(ids[t["a"]], ids[t["b"]]) for t in links if t["kind"] == "request"]
    subsets = {
        task: [r for r in rows if r["task"] == task] for task in ("single", "recall")
    }
    out["archived_on_released_ids"] = {
        **{s: compare(t, "archive") for s, t in subsets.items()},
        "request": joint(rows, pa, "archive"),
        "lists": rank(rows, groups, "archive"),
        "mixed": rank(rows, groups, "archive", mixed=True),
    }
    if name == "checkpoint-247":
        other = [
            r for k, r in zip(y, rows) if r["task"] == "single" and not y[k]["pilot"]
        ]
        out["archived_order_outside_pilot"] = compare(
            other, "archive", "prefix_trim", "img"
        )
        return out
    names = list(y)
    complete = [
        (i, j)
        for i, j in pa
        if all(fresh[names[n], mode] is not None for n in (i, j) for mode in MODES)
    ]
    all_modes = {}
    for mode in MODES:
        z = [
            dict(r, arm={"txt": fresh[k, mode], "img": fresh[k, mode]})
            for k, r in zip(y, rows)
        ]
        all_modes[mode] = joint(z, complete, "arm")["txt"]
    out["request_pairs_valid_all_three"] = {"n": len(complete), "modes": all_modes}
    out["new_minus_old_prompt"] = {}
    for mode in mode_map.values():
        cooked = [dict(r, version=r["prompt"][mode]) for r in rows]
        out["new_minus_old_prompt"][mode] = {
            s: compare([r for r in cooked if r["task"] == s], "version", "old", "new")
            for s in subsets
        }
    return out


def run_counts(model):
    path = ROOT / "scores" / (model + ".jsonl")
    v = list(lines(path))
    p = {(r["id"], r["mode"]): r for r in v}
    keys = {k for k, m in p}
    require(
        len(p) == len(v) == 3 * len(keys) and all(m in MODES for k, m in p),
        "Invalid run keys",
    )
    require(
        all(
            r["attempts"] in range(1, 4)
            and (
                (r["score"] is None and r["attempts"] == 3 and r["error"])
                or (r["score"] is not None and r["error"] is None)
            )
            for r in v
        ),
        "Invalid retry metadata",
    )
    require(
        all(
            r["render"] == "verified"
            and (r["visual_tokens"] > 0) == (r["mode"] != "text")
            for r in v
        ),
        "Invalid render metadata",
    )
    b = [(p[k, "image_last"], p[k, "image_first"]) for k in keys]
    return dict(
        model=model,
        rubric_sha256=sha256((ROOT / "prompts/rubric_zh.txt").read_bytes()).hexdigest(),
        input_rows=len(keys),
        planned=len(v),
        valid=sum(r["score"] is not None for r in v),
        dispatches=sum(r["attempts"] for r in v),
        first_valid_attempt=dict(
            Counter(str(r["attempts"]) for r in v if r["score"] is not None)
        ),
        failed_after_retries=dict(Counter(r["error"] for r in v if r["score"] is None)),
        token_order_verified=sum(r["render"] == "verified" for r in v),
        matched_order_renders=len(b),
        same_visual_length=sum(u["visual_tokens"] == v["visual_tokens"] for u, v in b),
        same_text_tokens_after_block_removal=sum(
            u["text_digest"] == v["text_digest"] for u, v in b
        ),
    )


def matched_order(data):
    """Hold item support fixed across the three model configurations."""
    x, y, links, lists, meta = load(data)
    old = json.loads((ROOT / "archive/records.json").read_text())["records"]
    names = ("qwen-base", "internvl")
    predictions = {
        m: submissions(ROOT / "scores" / (m + ".jsonl"), x)[0] for m in names
    }
    qids = {k: g["group"] for g in lists for k in g["items"] if k}
    output = {}
    for split in ("outside_pilot", "outside_pilot_products", "recall"):
        items = []
        for k, v in y.items():
            if split == "recall":
                if v["task"] != "recall":
                    continue
            elif (
                v["task"] != "single"
                or v["pilot_product" if split == "outside_pilot_products" else "pilot"]
            ):
                continue
            st = old[int(k[2:]) - 1]["checkpoint-247"]
            r = {
                "y": v["label"],
                "checkpoint-247": {"first": st["prefix_trim"], "last": st["img"]},
            }
            if "product" in v:
                r["product"] = v["product"]
            else:
                r["qid"] = qids[k]
            for m in names:
                r[m] = {b: predictions[m][k, "image_" + b] for b in ("first", "last")}
            items.append(r)
        models = (*names, "checkpoint-247")
        shared = [
            r
            for r in items
            if all(r[m][b] is not None for m in models for b in ("first", "last"))
        ]
        output[split] = dict(
            planned=len(items),
            common=len(shared),
            models={m: compare(shared, m, "first", "last") for m in models},
        )
    return output
