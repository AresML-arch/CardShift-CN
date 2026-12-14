"""CardShift-CN tools. See README.md for a complete worked example."""

import argparse
import json
from pathlib import Path
from .dataset import load, MODES, DEFAULT_DATA
from .contract import lexical
from .predict import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    verify = commands.add_parser(
        "verify",
        help="Validate release hashes, pairs, references and original positions",
    )
    run = commands.add_parser(
        "predict", help="Send inputs without labels to a local server"
    )
    run.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    run.add_argument("--family", choices=["qwen", "internvl", "custom"], required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--ids", nargs="+")
    run.add_argument("--limit", type=int)
    run.add_argument("--out", required=True, type=Path)
    score = commands.add_parser(
        "score", help="Score existing predictions, including partial coverage"
    )
    score.add_argument("predictions", type=Path)
    score.add_argument("--out", type=Path)
    base = commands.add_parser(
        "lexical", help="Build the character-bigram baseline on CPU"
    )
    base.add_argument("--out", type=Path, required=True)
    for cmd in (verify, run, score, base):
        cmd.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    if args.action == "verify":
        print(json.dumps(load(args.data, True)[-1], indent=2))
    elif args.action == "predict":
        predict(args)
    elif args.action == "lexical":
        from .dataset import inputs

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as f:
            for key, row in inputs(args.data).items():
                fields = row["product_text"].split("\n")
                fraction = lexical(
                    row["query"],
                    fields[0].removeprefix("商品标题："),
                    fields[1].removeprefix("型号："),
                )
                f.write(
                    json.dumps(
                        dict(id=key, mode="text", score=4 if fraction > 0 else 0)
                    )
                    + "\n"
                )
        print(
            "Binary overlap predictions saved. Continuous lexical nDCG is computed separately by score."
        )
    else:
        from .metrics import score as calculate

        result = calculate(args.data, args.predictions)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
            )
        print("Coverage:", result["coverage"])
        for name in ("single", "recall"):
            for mode, v in result["absolute"][name].items():
                if v["n"]:
                    print(
                        name,
                        mode,
                        "correct",
                        v["correct"],
                        "valid",
                        v["n"],
                        "planned",
                        v["planned"],
                        "sensitivity",
                        v["recall"],
                        "specificity",
                        v["specificity"],
                    )
        for mode, v in result["ranking"].items():
            if v["lists"]["eligible"]["queries"]:
                print(mode, "nDCG@4", v["lists"]["eligible"]["ndcg"])
        if not args.out:
            print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
