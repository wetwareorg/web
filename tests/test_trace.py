import hashlib
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ref"))
import compose  # noqa: E402
import deep  # noqa: E402
import tensor  # noqa: E402
import trace  # noqa: E402
import web  # noqa: E402

PINS = json.loads(Path(ROOT, "web.json").read_text())
TR = PINS["traces"]


def path(p):
    return Path(ROOT, p)


def blob(p):
    return path(p).read_bytes()


def refuses(test, code, fn, *args, **kw):
    with test.assertRaises(web.Refusal) as e:
        fn(*args, **kw)
    test.assertEqual(e.exception.code, code)


TARGET = compose.luma_target(web.read_png(path("samples/astronaut-64.png")))
USES = [([blob(u["input"])], compose.luma_target(web.read_png(path(u["media"])))) for u in PINS["klines"]["uses"]]
KLINES = [(path(k["path"]).read_text("ascii"), USES) for k in PINS["klines"]["kline"]]
ASTRO, LUMA, CURVE = blob("samples/astronaut-64.web"), blob("samples/luma.web"), blob("samples/astronaut-64.curve.web")


class Samples(unittest.TestCase):
    def test_pinned_traces(self):  # Y1
        self.assertEqual(hashlib.sha256(TR["critic"]["program"].encode()).hexdigest(), TR["critic"]["id"])
        self.assertEqual(trace.CRITIC_ID, TR["critic"]["id"])
        for r in TR["records"]:
            text = path(r["path"]).read_text("ascii")
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), r["sha256"])
            hd = trace.verify(text, [blob(p) for p in r["steps"]], TARGET, KLINES)
            self.assertEqual(hd, r.get("trace_head"))
            self.assertEqual(hd is not None, r["committed"])
            self.assertEqual([u for *_, u, _ in trace.parse(text)[1]], r["utility"])
            if not r["committed"]:
                self.assertEqual(trace.parse(text)[2], r["refused"])

    def test_committed_by_its_kline(self):  # Y3
        r = TR["records"][0]
        k = next(k for k in PINS["klines"]["kline"] if k["name"] == r["by"])
        self.assertEqual(trace.parse(path(r["path"]).read_text("ascii"))[2][1], k["head"])

    def test_tensor_maps(self):
        for m in PINS["tensors"]["maps"]:
            if m["kind"] == "trace":
                b = tensor.of_file("trace", path(m["of"]))
                self.assertEqual((tensor.root(b), len(b)), (m["root"], m["bytes"]))
                refuses(self, "kind_mismatch", tensor.inverse, b)


class Steps(unittest.TestCase):
    def test_step_pattern_accepts_four_channels(self):
        roots = ["a" * 64, "b" * 64, "c" * 64, "d" * 64]
        line = f"%step 0 web={roots[0]} in={roots[1]} out={roots[2]} d=4 utility=none id={roots[3]}"
        self.assertIsNotNone(trace.STEP.fullmatch(line))

    def test_a_step_is_a_stage(self):  # Y2
        rows = trace.steps([ASTRO, LUMA], TARGET)
        outs = deep.compose([ASTRO, LUMA])
        self.assertEqual([r[2] for r in rows], [deep.out_root(o) for o in outs])
        self.assertEqual(rows[1][1], rows[0][2])
        self.assertEqual(rows[0][1], trace.grid_root((64, 64)))
        self.assertEqual(rows[1][5], trace.step_id(web.root(LUMA), rows[0][2], rows[1][2]))

    def test_step_id_does_not_depend_on_the_trace(self):  # Y2
        a = trace.steps([ASTRO, LUMA], TARGET)
        b = trace.steps([ASTRO, LUMA, CURVE], TARGET[::-1].copy())
        self.assertEqual([r[5] for r in a], [r[5] for r in b[:2]])

    def test_head_binds_every_step(self):  # Y4
        a = trace.record([ASTRO, LUMA], TARGET, KLINES)
        b = trace.record([ASTRO, LUMA], TARGET[::-1].copy(), KLINES)
        self.assertNotEqual(trace.head(a), trace.head(b))
        t, rows, _ = trace.parse(a)
        self.assertEqual(trace.head(a), trace.chain(t, [r[5] for r in rows])[-1])


class Commit(unittest.TestCase):  # Y3
    def test_needs_a_recalled_kline(self):
        self.assertIsNone(trace.head(trace.record([ASTRO, LUMA], TARGET)))
        self.assertEqual(trace.parse(trace.record([ASTRO, LUMA], TARGET))[2], "not_kline")
        one_use = compose.record([LUMA], [compose.use([ASTRO], [LUMA], TARGET)])
        self.assertEqual(trace.parse(trace.record([ASTRO, LUMA], TARGET, [(one_use, USES[:1])]))[2], "not_kline")

    def test_forged_recall_is_refused(self):  # Y5
        forged = KLINES[1][0].replace("34.42", "35.00")
        self.assertTrue(compose.recalled(forged))
        refuses(self, "mismatch", trace.record, [ASTRO, LUMA, CURVE], TARGET, [(forged, USES)])
        refuses(self, "mismatch", trace.record, [ASTRO, LUMA], TARGET, [(KLINES[0][0], USES[:1])])
        for offers in ([KLINES[0], (KLINES[0][0], USES[:1])], [(KLINES[0][0], USES[:1]), KLINES[0]]):
            refuses(self, "mismatch", trace.record, [ASTRO, LUMA], TARGET, offers)

    def test_needs_gain(self):
        self.assertEqual(trace.parse(trace.record([ASTRO], TARGET, KLINES))[2], "no_gain")
        self.assertEqual(trace.judge([ASTRO, LUMA, CURVE], [None, 32.47, 32.47], KLINES), (None, "no_gain"))

    def test_claimed_utility_is_recomputed(self):  # Y5
        text = path(TR["records"][0]["path"]).read_text("ascii")
        refuses(self, "mismatch", trace.verify, text.replace("utility=32.47", "utility=40.00"), [ASTRO, LUMA], TARGET, KLINES)
        refuses(self, "mismatch", trace.verify, text, [ASTRO, LUMA], TARGET, KLINES[1:])


class Refusals(unittest.TestCase):  # Y6
    def setUp(self):
        self.text = path(TR["records"][0]["path"]).read_text("ascii")

    def test_grammar(self):
        for bad in [self.text.replace("\n", "\r\n"), self.text[:-1], self.text.replace("steps=2", "steps=3"),
                    self.text.replace("%step 1", "%step 2"),
                    self.text.replace("%trace 4b", "%trace 4c").replace(" kline=", " k="), "%trace1\n"]:
            refuses(self, "bad_trace", trace.parse, bad)

    def test_head(self):
        hd = TR["records"][0]["trace_head"]
        refuses(self, "bad_head", trace.head, self.text.replace(hd, "0" * 64))
        sid = trace.parse(self.text)[1][1][5]
        refuses(self, "bad_head", trace.head, self.text.replace(sid, "0" * 64))

    def test_replay(self):
        refuses(self, "root_mismatch", trace.verify, self.text, [ASTRO, CURVE], TARGET, KLINES)
        refuses(self, "bad_stage", trace.verify, self.text, [ASTRO], TARGET, KLINES)
        refuses(self, "shape_mismatch", trace.record, [ASTRO, LUMA], TARGET[:32], KLINES)


if __name__ == "__main__":
    unittest.main()
