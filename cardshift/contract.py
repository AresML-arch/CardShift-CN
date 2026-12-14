"""Reference payload, lexical baseline and strict output parser. No service calls."""

import json, re, unicodedata


def unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("duplicate field")
    return d


def parse_reply(raw, allow_fence=False):
    if allow_fence:
        wrapper = re.fullmatch(
            r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*", raw, flags=re.I | re.S
        )
        if wrapper:
            raw = wrapper[1]
    try:
        obj = json.loads(raw, object_pairs_hook=unique)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict) or set(obj) != {"reason", "score"}:
        return None
    if not isinstance(obj["reason"], str) or not obj["reason"].strip():
        return None
    s = obj["score"]
    return s if type(s) is int and s in range(5) else None


def payload(rubric, request, product, image_url=None, image_first=False):
    text = rubric + "\n\n# 用户意图：\n" + request + "\n\n# 商品信息：\n" + product
    parts = [dict(type="text", text=text.lstrip() if image_first else text)]
    if image_url is not None:
        parts.append(dict(type="image_url", image_url={"url": image_url}))
        if image_first:
            parts.reverse()
    return [{"role": "user", "content": parts}]


def lexical(q, title, variant):
    def grams(text):
        t = "".join(
            c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum()
        )
        return set(zip(t, t[1:]))

    g = grams(q)
    return len(g & (grams(title) | grams(variant))) / len(g) if g else 0.0
