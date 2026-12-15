"""Run the first-response diagnostic with a local server, without reading labels."""

from pathlib import Path
import sys, json, argparse
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardshift.predict import build, evidence
from cardshift.dataset import inputs
from cardshift.contract import parse_reply

MODES = {"text": "text", "first": "image_first", "last": "image_last"}


def run(args):
    if args.workers not in range(1, 33) or not 1 <= args.port <= 65535:
        raise ValueError("Invalid server settings")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("Limit must be positive")
    cfg = json.loads((ROOT / "archive/protocol.json").read_text(encoding="utf8"))
    rubric = (
        (
            ROOT
            / "prompts"
            / ("rubric_zh.txt" if args.prompt == "full" else "compact_zh.txt")
        )
        .read_bytes()
        .decode("utf8")
    )
    family = "qwen" if args.model == "qwen-base" else "internvl"
    selected = [r for k, r in inputs(args.data).items() if not k.endswith("-r")][
        : args.limit
    ]
    client = build_opener(ProxyHandler({}))

    def one(x):
        r, m = x
        payload = build(r, MODES[m], args.data, cfg, rubric, args.model, family)
        req = Request(
            "http://127.0.0.1:%d/v1/chat/completions" % args.port,
            json.dumps(payload, ensure_ascii=False).encode(),
            {"Content-Type": "application/json"},
        )
        result = {
            "id": r["id"],
            "mode": m,
            "strict": None,
            "unfenced": None,
            "visual_tokens": None,
        }
        try:
            with client.open(req, timeout=210) as f:
                obj = json.loads(f.read())
            check = evidence(obj["prompt_token_ids"], family, MODES[m])
            if check["render"] != "verified":
                raise ValueError("Unverified rendering")
            raw = obj["choices"][0]["message"]["content"]
            result.update(
                visual_tokens=check["visual_tokens"],
                strict=parse_reply(raw),
                unfenced=parse_reply(raw, True),
            )
            return result, dict(id=r["id"], mode=m, response=obj)
        except (
            URLError,
            TimeoutError,
            IndexError,
            KeyError,
            ValueError,
            TypeError,
            OSError,
        ) as exc:
            return result, dict(id=r["id"], mode=m, error=type(exc).__name__)

    path = args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    audit = path.with_name(path.name + ".audit")
    if audit.exists() or path.exists():
        raise FileExistsError("Choose a fresh output path")
    failures = 0
    with (
        path.open("x", encoding="utf8") as f,
        audit.open("x", encoding="utf8") as g,
        ThreadPoolExecutor(args.workers) as pool,
    ):
        for r, e in pool.map(one, ((r, m) for r in selected for m in MODES)):
            failures += int("error" in e)
            f.write(json.dumps(r) + "\n")
            f.flush()
            g.write(json.dumps(e, ensure_ascii=False) + "\n")
            g.flush()
    if failures:
        raise SystemExit(
            f"{failures} transport or rendering failures, see local .audit file"
        )
    print(
        "Recorded",
        len(selected) * len(MODES),
        "first replies, including parser failures.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT.parent / "CardShift-CN-data")
    p.add_argument("--model", choices=["qwen-base", "internvl"], required=True)
    p.add_argument("--prompt", choices=["full", "short"], required=True)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
