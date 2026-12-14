"""Read the public split. The inference entry point only opens inputs and images."""

from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
import re

ROOT = Path(__file__).resolve().parents[1]
MODES = ("text", "image_last", "image_first")
DEFAULT_DATA = ROOT.parent / "CardShift-CN-data"


def require(value, why):
    if not value:
        raise ValueError(why)


def lines(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def single_id(path):
    out = {}
    for r in lines(path):
        key = r["id"]
        require(
            key not in out and re.fullmatch(r"CS\d{4}(-r)?", key),
            f"Invalid or repeated ID {key}",
        )
        out[key] = r
    return out


def image_bytes(root, row):
    rel = row["image"]
    require(re.fullmatch(r"images/[a-f0-9]{2}/[a-f0-9]{64}\.(png|jpg)", rel), rel)
    p = (root / rel).resolve()
    require(root.resolve() in p.parents, "Image path outside release")
    buf = p.read_bytes()
    require(sha256(buf).hexdigest() == p.stem, "Image digest mismatch at " + row["id"])
    return buf


def inputs(root):
    rows = single_id(root / "inputs.jsonl")
    for k, r in rows.items():
        require(
            set(r) == {"id", "query", "product_text", "image"},
            "Unexpected field in inference input",
        )
        require(
            all(isinstance(v, str) and v.strip() for v in r.values()),
            "Empty input at " + k,
        )
    return rows


def load(root, verify_images=False):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    require(manifest.get("release") == "1.0.0", "Unsupported data version")
    for name in (
        "inputs.jsonl",
        "references.jsonl",
        "pairs.jsonl",
        "lists.jsonl",
        "media.json",
    ):
        require(
            sha256((root / name).read_bytes()).hexdigest() == manifest["files"][name],
            "Changed " + name,
        )
    media = json.loads((root / "media.json").read_text(encoding="utf-8"))
    x = inputs(root)
    y = single_id(root / "references.jsonl")
    pairs = list(lines(root / "pairs.jsonl"))
    pools = list(lines(root / "lists.jsonl"))
    require(set(y) == {k for k in x if not k.endswith("-r")}, "Reference set mismatch")
    require(
        len(x) == manifest["inference_rows"] and len(y) == manifest["base_records"],
        "Record count mismatch",
    )
    require(
        Counter(t["task"] for t in y.values()) == manifest["tasks"],
        "Task count mismatch",
    )
    require(
        {r["image"] for r in x.values()} == set(media)
        and len(media) == manifest["distinct_files"],
        "Media set mismatch",
    )
    require(all(v["label"] in (0, 1) for v in y.values()), "Non-binary reference")
    seen = set()
    for row in x.values():
        path = row["image"]
        if path not in seen and verify_images:
            buf = image_bytes(root, row)
            require(
                len(buf) == media[path]["bytes"]
                and Path(path).stem == media[path]["sha256"],
                path,
            )
            seen.add(path)
    paired = set()
    kinds = Counter()
    for pair in pairs:
        i, j, kind = pair["a"], pair["b"], pair["kind"]
        require((i, j) not in paired and i != j, "Repeated pair")
        paired.add((i, j))
        kinds[kind] += 1
        u, v = x[i], x[j]
        require(
            y[i]["task"] == "single" and u["product_text"] == v["product_text"],
            "Mismatched pair",
        )
        if kind == "frame":
            require(
                j == i + "-r"
                and u["query"].startswith("查找")
                and v["query"] == "我想找" + u["query"][2:]
                and u["image"] == v["image"],
                i,
            )
        else:
            require(
                y[i]["label"] == 1 and y[j]["label"] == 0 and y[j]["task"] == "single",
                i,
            )
            if kind == "request":
                require(
                    y[i]["product"] == y[j]["product"]
                    and u["image"] == v["image"]
                    and y[i]["category"] == y[j]["category"],
                    i,
                )
                s, t = u["query"], v["query"]
                require(
                    s != t
                    and pair["single_char"]
                    == (len(s) == len(t) and sum(l != r for l, r in zip(s, t)) == 1),
                    i,
                )
                kinds["single_char"] += int(pair["single_char"])
            else:
                require(
                    kind == "photo"
                    and u["image"] != v["image"]
                    and u["query"] == v["query"],
                    i,
                )
    require(
        kinds == manifest["pairs"] and len(x) == len(y) + kinds["frame"],
        "Pair counts differ",
    )
    ids = []
    for pool in pools:
        group = [k for k in pool["items"] if k is not None]
        require(
            len(pool["items"]) == 4 and len({x[k]["query"] for k in group}) == 1,
            pool["group"],
        )
        ids.extend(group)
    require(
        len(pools) == len({q["group"] for q in pools}) == manifest["queries"],
        "Bad pool count",
    )
    require(
        set(ids) == {k for k in y if y[k]["task"] == "recall"}
        and len(ids) == len(set(ids)),
        "Bad pool membership",
    )
    return x, y, pairs, pools, manifest
