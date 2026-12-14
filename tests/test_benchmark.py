import json
import tempfile
import unittest
from pathlib import Path
from cardshift.contract import parse_reply, lexical, payload
from cardshift.metrics import submissions, rates
from cardshift.predict import evidence
from archive.replay import joint, rank, boot, summary
from serve import command


class Semantics(unittest.TestCase):
    def test_parser(self):
        s = '{"reason":"mismatch","score":2}'
        self.assertEqual(parse_reply(s), 2)
        for v in (
            '{"reason":"x","score":2,"score":4}',
            '{"reason":"x","score":true}',
            '{"score":3.0,"reason":"x"}',
            '{"reason":" ","score":3}',
            s + "!",
            '{"score":3,"reason":"x","extra":0}',
        ):
            self.assertIsNone(parse_reply(v))
        fence = chr(96) * 3 + "json\n" + s + "\n" + chr(96) * 3
        self.assertIsNone(parse_reply(fence))
        self.assertEqual(parse_reply(fence, True), 2)

    def test_fields(self):
        self.assertEqual(lexical("aB", "Ａ", "Ｂ"), 0)
        self.assertEqual(lexical("蓝色", "蓝色外套", ""), 1)
        self.assertEqual(lexical("", "any", ""), 0)
        self.assertEqual(len(payload("rule", "q", "v")[0]["content"]), 1)
        for first in (True, False):
            msg = payload("\nrule", "q", "v", "data:image/jpeg;base64,example", first)[
                0
            ]["content"]
            self.assertEqual(msg[int(not first)]["type"], "image_url")
            self.assertEqual(
                msg[int(first)]["text"].strip(),
                "rule\n\n# 用户意图：\nq\n\n# 商品信息：\nv",
            )

    def test_threshold_and_failure(self):
        r = rates(summary([dict(y=x) for x in [0, 1, 1]], [2, 3, None]))
        self.assertEqual(r["accuracy"], 1)
        self.assertEqual(r["coverage"], 2 / 3)
        self.assertIsNone(rates(summary([dict(y=0)], [None]))["accuracy"])

    def test_duplicate_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "pred.jsonl"
            r = dict(id="key", mode="image_last", score=4)
            for rows in (
                [r, r],
                [dict(r, id="bad")],
                [dict(r, score=True)],
                [dict(r, score="1")],
                [dict(r, mode="unsupported")],
            ):
                f.write_text("".join(json.dumps(v) + "\n" for v in rows))
                with self.assertRaises(ValueError):
                    submissions(f, {"key"})

    def test_pairs(self):
        cards = [
            dict(
                y=1,
                product="1",
                cond="fit",
                m=dict(txt=2, img=4, frame_txt=2, frame_img=4),
            ),
            dict(y=0, product="1", cond="fit", m=dict(txt=2, img=4)),
        ]
        stats = joint(cards, [(0, 1)], "m")
        self.assertEqual(stats["txt"]["joint"], 0)
        self.assertEqual(stats["img"]["both_accept"], 1)
        stable = joint(cards, [(0, 0)], "m", True)
        self.assertEqual(stable["txt"]["both_wrong"], 1)
        self.assertEqual(stable["img"]["joint"], 1)

    def test_ties_and_eligibility(self):
        rows = [
            dict(y=y, lex=0, m=dict(img=4 if y else 2, txt=2))
            for y in [0, 1, 0, 0, 0, 0, 0, 0]
        ]
        z = rank(rows, [[0, 1, 2, 3], [4, 5, 6, 7], [4, None, None, None]], "m")
        self.assertAlmostEqual(z["txt"]["mean"], z["original"]["mean"])
        self.assertEqual(z["img"]["mean"], 1)
        self.assertEqual(z["diff"]["n"], 1)
        self.assertEqual(z["counts"]["all_negative"], 1)

    def test_cluster_weight(self):
        d = boot([(0, 0), (0, 0), (1, 1)])
        self.assertEqual((d["k"], d["n"], d["mean"]), (2, 3, 1 / 3))

    def test_real_render_checks(self):
        a = [248045, 846, 198]
        img = [248053, 248056, 248054]
        text = [142] * 55
        for mode, t in [
            ("image_first", a + img + text),
            ("image_last", a + text + img),
        ]:
            self.assertEqual(evidence(t, "qwen", mode)["visual_tokens"], 1)
            with self.assertRaises(ValueError):
                evidence(t, "qwen", "text")
        with self.assertRaises(ValueError):
            evidence(a + text + img, "qwen", "image_first")
        self.assertIn("--mm-processor-kwargs", command("qwen-base", 8000))
        self.assertIn("--trust-remote-code", command("internvl", 8000))


if __name__ == "__main__":
    unittest.main()
