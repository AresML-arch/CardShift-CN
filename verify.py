"""Replay historical results offline. Pass --data DIR to include release checks."""

import argparse, hashlib, json, math
from archive.replay import compute
from cardshift.audit import release_checks, run_counts, matched_order
from cardshift.metrics import score
from cardshift.dataset import load, ROOT, require
from pathlib import Path


def check(a, b, path):
    if isinstance(a, float):
        require(math.isclose(a, b, abs_tol=1e-11, rel_tol=0), path)
    elif isinstance(a, list):
        require(len(a) == len(b), path)
        for n, (x, y) in enumerate(zip(a, b)):
            check(x, y, f"{path}[{n}]")
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), path + " / keys")
        for k in a:
            check(a[k], b[k], path + "/" + str(k))
    else:
        require(a == b, path)


def verify(name, value):
    check(json.loads((ROOT / name).read_text(encoding="utf8")), value, name)
    print("Passed", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    args = p.parse_args()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    print("Passed code and score manifest", flush=True)
    records = json.loads((ROOT / "archive/records.json").read_text())
    verify("archive/expected.json", compute(records))
    if args.data:
        load(args.data, True)
        print("Passed all media and data checks", flush=True)
        verify("reports/order-common.json", matched_order(args.data))
        for model in records["models"]:
            verify("reports/" + model + "-audit.json", release_checks(args.data, model))
            if model != "checkpoint-247":
                verify("reports/" + model + "-run.json", run_counts(model))
                verify(
                    "reports/" + model + ".json",
                    score(args.data, ROOT / "scores" / (model + ".jsonl")),
                )
    else:
        print(
            "Historical audit complete. For public inputs add --data ../CardShift-CN-data"
        )
