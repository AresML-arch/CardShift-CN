"""Recompute the release analyses from numeric scores and check all artifacts."""

from pathlib import Path
import argparse, hashlib, json, math
import replay, stress

D = Path(__file__).resolve().parent


def validate(a, b, path=""):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(path + " keys")
        for k in a:
            validate(a[k], b[k], path + "/" + k)
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ValueError(path + " length")
        for i, (x, y) in enumerate(zip(a, b)):
            validate(x, y, path + "/" + str(i))
    elif isinstance(a, float):
        if not math.isclose(a, b, rel_tol=0, abs_tol=1e-10):
            raise ValueError(path)
    elif a != b:
        raise ValueError(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=D.parents[1] / "CardShift-CN-data")
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for verification")
    for row in (D / "SHA256SUMS").read_text().splitlines():
        h, f = row.split("  ", 1)
        if hashlib.sha256((D / f).read_bytes()).hexdigest() != h:
            raise ValueError(f)
    for f, h in json.loads((D / "pins.json").read_text()).items():
        path = args.data / f[5:] if f.startswith("data/") else D.parent / f
        if hashlib.sha256(path.read_bytes()).hexdigest() != h:
            raise ValueError(f)
    validate(
        json.loads((D / "metrics/report.json").read_text()), replay.compute(args.data)
    )
    stress.test()
    validate(
        json.loads((D / "metrics/stress.json").read_text()),
        stress.compute(args.data, D.parent / "archive", D / "inputs"),
    )
    if args.refit:
        import lexical

        rows, result = lexical.compute(args.data)
        validate(lexical.read(D / "inputs/oof.jsonl"), rows)
        extra = {
            str(k): lexical.compute(args.data, k)[1] for k in range(20261215, 20261220)
        }
        validate(
            json.loads((D / "inputs/probes.json").read_text()),
            {"main": result, "additional_seeds": extra},
        )
        print("Request, listing and joint text probes matched on all six splits.")
    print("All requested first-reply checks passed.")


if __name__ == "__main__":
    main()
