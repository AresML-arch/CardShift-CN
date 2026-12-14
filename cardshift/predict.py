"""Score unlabelled rows on a local OpenAI-compatible server. Only loopback is accepted."""

from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
import time
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler
from .dataset import inputs, image_bytes, ROOT, require
from .contract import payload, parse_reply


def evidence(ids, family, mode):
    """Check the rendered order on the two pinned model families, not just request order."""
    start, pad, stop = (
        (151669, 151671, 151670) if family == "internvl" else (248053, 248056, 248054)
    )
    if not ids:
        return {"render": "unavailable"}
    n = ids.count(pad)
    if mode == "text":
        if n or start in ids or stop in ids:
            raise ValueError("unexpected_image")
        body = ids
    else:
        if ids.count(start) != 1 or ids.count(stop) != 1:
            raise ValueError("wrong_block_count")
        i, j = ids.index(start), ids.index(stop)
        if n == 0 or j - i - 1 != n or ids[i + 1 : j] != [pad] * n:
            raise ValueError("bad_visual_block")
        if mode == "image_first" and i != 3:
            raise ValueError("image_not_first")
        if mode == "image_last" and (i < 50 or len(ids) - j > 15):
            raise ValueError("image_not_last")
        body = ids[:i] + ids[j + 1 :]
    return dict(
        render="verified",
        visual_tokens=n,
        text_digest=hashlib.sha256(
            json.dumps(body, separators=(",", ":")).encode()
        ).hexdigest(),
    )


def build(row, mode, root, config, rubric, name, family):
    uri = None
    if mode != "text":
        b = image_bytes(root, row)
        kind = "png" if row["image"].endswith(".png") else "jpeg"
        uri = "data:image/" + kind + ";base64," + b64encode(b).decode()
    req = {
        "model": name,
        **config["sampling"],
        "messages": payload(
            rubric, row["query"], row["product_text"], uri, mode == "image_first"
        ),
    }
    if family == "qwen":
        req["chat_template_kwargs"] = config["qwen_template_kwargs"]
    if family == "custom":
        req.pop("return_token_ids", None)
    return req


def predict(args):
    if args.family not in ("qwen", "internvl", "custom"):
        raise ValueError("unknown family")
    ep = urlsplit(args.endpoint)
    require(
        ep.scheme == "http"
        and ep.hostname in ("localhost", "127.0.0.1", "::1")
        and not ep.username
        and not ep.password
        and not ep.fragment
        and not ep.query
        and ep.path.rstrip("/") in ("", "/v1"),
        "Use a local HTTP endpoint, for example http://127.0.0.1:8000/v1",
    )
    require(1 <= args.workers <= 64, "workers must be 1..64")
    cfg = json.loads((ROOT / "archive/protocol.json").read_text(encoding="utf8"))
    rubric = (ROOT / "prompts/rubric_zh.txt").read_bytes().decode("utf8")
    selected = inputs(args.data)
    if args.ids:
        selected = {i: selected[i] for i in args.ids}
    if args.limit:
        require(args.limit > 0, "limit must be positive")
        selected = dict(list(selected.items())[: args.limit])
    require(len(set(args.modes)) == len(args.modes), "duplicate mode")
    opener = build_opener(ProxyHandler({}))
    url = ep.scheme + "://" + ep.netloc + "/v1/chat/completions"

    def submit(job):
        row, mode = job
        req = build(row, mode, args.data, cfg, rubric, args.model, args.family)
        encoded = json.dumps(req, ensure_ascii=False, separators=(",", ":")).encode()
        log = []
        score = None
        error = None
        audit = {}
        for t in range(1, 4):
            raw = None
            try:
                headers = {"Content-Type": "application/json"}
                if os.getenv("CARDSHIFT_LOCAL_KEY"):
                    headers["Authorization"] = (
                        "Bearer " + os.environ["CARDSHIFT_LOCAL_KEY"]
                    )
                with opener.open(
                    Request(url, encoded, headers), timeout=210
                ) as response:
                    raw = json.loads(response.read())
                text = raw["choices"][0]["message"]["content"]
                if args.family != "custom":
                    audit = evidence(raw.get("prompt_token_ids"), args.family, mode)
                    if audit["render"] != "verified":
                        raise ValueError("no_token_ids")
                else:
                    audit = dict(render="unchecked")
                score = parse_reply(text)
                error = None if score is not None else "invalid_scoring_json"
            except Exception as exc:
                error = (
                    str(exc)
                    if type(exc) is ValueError
                    and str(exc)
                    in {
                        "unexpected_image",
                        "wrong_block_count",
                        "bad_visual_block",
                        "image_not_first",
                        "image_not_last",
                        "no_token_ids",
                    }
                    else type(exc).__name__
                )
            log.append(
                dict(
                    attempt=t,
                    utc=datetime.now(timezone.utc).isoformat(),
                    error=error,
                    response=raw,
                )
            )
            if score is not None:
                break
            if t != 3:
                time.sleep(0.2)
        item = dict(
            id=row["id"],
            mode=mode,
            score=score,
            attempts=len(log),
            error=error,
            **audit,
        )
        trace = dict(
            id=row["id"],
            mode=mode,
            model=args.model,
            request_sha256=hashlib.sha256(encoded).hexdigest(),
            attempt_log=log,
        )
        return item, trace

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log = args.out.with_name(args.out.name + ".audit")
    require(
        not log.exists() and not args.out.exists(),
        "Use new output paths; existing runs are preserved",
    )
    jobs = [(r, m) for r in selected.values() for m in args.modes]
    valid = 0
    with (
        args.out.open("x", encoding="utf8") as a,
        log.open("x", encoding="utf8") as b,
        ThreadPoolExecutor(args.workers) as pool,
    ):
        for i, (item, trace) in enumerate(pool.map(submit, jobs), 1):
            a.write(json.dumps(item, ensure_ascii=False) + "\n")
            a.flush()
            b.write(json.dumps(trace, ensure_ascii=False) + "\n")
            b.flush()
            valid += int(item["score"] is not None)
            if i % 50 == 0:
                print(f"{i}/{len(jobs)} | {valid} valid", flush=True)
    print(f"Completed {len(jobs)}, valid {valid}, failed {len(jobs) - valid}.")
    if not valid:
        raise SystemExit("No valid predictions. See the local .audit file for errors.")
