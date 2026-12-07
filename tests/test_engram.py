import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ref"))
import compose  # noqa: E402
import deep  # noqa: E402
import project  # noqa: E402
import trace  # noqa: E402
import web  # noqa: E402

PINS = json.loads(Path(ROOT, "web.json").read_text())
EN = PINS["engram"]
VIEW = EN["target_view"].split(" bounds=")[1].split(" ")[0]


def path(p):
    return Path(ROOT, p)


def blob(p):
    return path(p).read_bytes()


def refuses(test, code, fn, *args, **kw):
    with test.assertRaises(web.Refusal) as e:
        fn(*args, **kw)
    test.assertEqual(e.exception.code, code)


def target(u):
    return project.project(project.load(path(u["source"])), 1, VIEW)


USES = [([blob(u["input"])], target(u)) for u in EN["uses"]]
KLINES = [(path(k["path"]).read_text("ascii"), USES) for k in EN["kline"]]
MAE = EN["critic"]["id"]


class Registry(unittest.TestCase):  # L6
    def test_closed_and_pinned(self):
        self.assertEqual(set(compose.UTILITIES), {"psnr-2dp", "inv-mae-2dp"})
        self.assertEqual(compose.DEFAULT_CRITIC, PINS["traces"]["critic"]["id"])
        self.assertEqual(compose.program("psnr-2dp"), PINS["traces"]["critic"]["program"])
        self.assertEqual(trace.CRITIC_ID, PINS["traces"]["critic"]["id"])
        self.assertEqual(compose.critic_id("inv-mae-2dp"), MAE)
        self.assertEqual(hashlib.sha256(EN["critic"]["program"].encode("ascii")).hexdigest(), MAE)
        refuses(self, "unknown_critic", compose.critic_id, "psnr")
        refuses(self, "unknown_critic", compose.utility, np.zeros((2, 1)), np.zeros((2, 1)), "0" * 64)

    def test_default_utility_unchanged(self):
        a, b = np.arange(16, dtype=np.uint8).reshape(4, 4, 1), np.full((4, 4, 1), 7, np.uint8)
        self.assertEqual(compose.utility(a, b), round(web.psnr(a, b), 2))
        self.assertIsNone(compose.utility(a, b[:2]))


class InvMae(unittest.TestCase):
    def ref(self, a, b):
        m = Fraction(int(np.abs(a.astype(np.int64) - b.astype(np.int64)).sum()), a.size)
        return Fraction(25500 - round(m * 100), 100)

    def test_exact(self):
        rng = np.random.default_rng(7)
        for n in [1, 2, 3, 7, 64, 1024, 3 * 4096]:
            a, b = rng.integers(0, 256, (n, 1), dtype=np.uint8), rng.integers(0, 256, (n, 1), dtype=np.uint8)
            u = compose.utility(a, b, MAE)
            self.assertEqual(compose.fmt(u), f"{float(self.ref(a, b)):.2f}")
            self.assertEqual(Fraction(compose.fmt(u)), self.ref(a, b))

    def test_half_even(self):
        # sum 1 over 200 points: MAE 0.005, 100 MAE = 0.5 -> 0, so 255.00; sum 3: 1.5 -> 2, so 254.98
        z = np.zeros((200, 1), np.uint8)
        for s, want in [(1, "255.00"), (3, "254.98"), (5, "254.98"), (7, "254.96")]:
            t = z.copy()
            t[:s] = 1
            self.assertEqual(compose.fmt(compose.utility(z, t, MAE)), want)

    def test_bounds(self):
        z, f = np.zeros((4, 1), np.uint8), np.full((4, 1), 255, np.uint8)
        self.assertEqual(compose.fmt(compose.utility(z, z, MAE)), "255.00")
        self.assertEqual(compose.fmt(compose.utility(z, f, MAE)), "0.00")

    def test_every_cent_formats(self):
        for c in range(25501):
            self.assertEqual(compose.fmt(c / 100), f"{c // 100}.{c % 100:02d}")


class Samples(unittest.TestCase):  # L1, Y1 under the inv-mae critic
    def test_targets_pinned(self):
        for u, (_, t) in zip(EN["uses"], USES):
            self.assertEqual(project.levels_root(t), u["target"])

    def test_stages_pinned(self):
        for s in EN["stages"]:
            b = blob(s["path"])
            self.assertEqual((web.root(b), len(b)), (s["root"], s["bytes"]))

    def test_pinned_klines(self):
        for k in EN["kline"]:
            with self.subTest(kline=k["name"]):
                text = path(k["path"]).read_text("ascii")
                self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), k["sha256"])
                self.assertEqual(compose.critic_of(text), MAE)
                self.assertEqual(compose.verify(text, [blob(p) for p in k["stages"]], USES), k["head"])
                self.assertEqual(compose.recalled(text), k["recalled"])
                _, _, uses = compose.parse(text)
                self.assertEqual([us for _, _, us in uses], k["utility"])
                self.assertEqual([d for d, _, _ in uses], k["deep"])

    def test_use_deep_heads_replay(self):
        for k in EN["kline"]:
            for (inputs, _), d in zip(USES, k["deep"]):
                full = inputs + [blob(p) for p in k["stages"]]
                self.assertEqual(deep.record(full).rsplit(" ", 1)[1].strip(), d)

    def test_pinned_traces(self):
        t = USES[0][1]
        for r in EN["traces"]:
            with self.subTest(trace=r["name"]):
                text = path(r["path"]).read_text("ascii")
                self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), r["sha256"])
                self.assertEqual(trace.critic_of(text), MAE)
                hd = trace.verify(text, [blob(p) for p in r["steps"]], t, KLINES)
                self.assertEqual(hd, r.get("trace_head"))
                self.assertEqual([s[4] for s in trace.parse(text)[1]], r["utility"])
                self.assertEqual(hd is not None, r["committed"])
                if not r["committed"]:
                    self.assertEqual(trace.parse(text)[2], r["refused"])

    def test_critic_scopes_recall(self):
        """A K-line scored by another critic is no recall witness, so the trace's replay refuses."""
        r = EN["traces"][0]
        text = path(r["path"]).read_text("ascii")
        steps = [blob(p) for p in r["steps"]]
        refuses(self, "mismatch", trace.verify, text, steps, USES[0][1], [])
        psnr_kline = compose.record(steps[1:], [compose.use(i, steps[1:], t) for i, t in USES])
        self.assertTrue(compose.recalled(psnr_kline))
        refuses(self, "mismatch", trace.verify, text, steps, USES[0][1], [(psnr_kline, USES)])

    def test_default_record_bytes_unchanged(self):
        k = PINS["klines"]["kline"][0]
        text = path(k["path"]).read_text("ascii")
        self.assertNotIn("critic=", text)
        self.assertEqual(compose.critic_of(text), compose.DEFAULT_CRITIC)


class Refusals(unittest.TestCase):
    def setUp(self):
        self.text = path(EN["kline"][0]["path"]).read_text("ascii")

    def test_kline_critic_field(self):
        refuses(self, "unknown_critic", compose.parse, self.text.replace(MAE, "0" * 64))
        refuses(self, "bad_kline", compose.parse, self.text.replace(MAE, compose.DEFAULT_CRITIC))
        refuses(self, "bad_kline", compose.parse, self.text.replace(" critic=", " critic= "))
        refuses(self, "unknown_critic", compose.record, [blob("samples/distance.web")], [], "0" * 64)

    def test_kline_utility_forged(self):
        refuses(self, "mismatch", compose.verify, self.text.replace("237.97", "237.98"), [blob("samples/distance.web")], USES)
        stripped = self.text.replace(f" critic={MAE}", "")
        refuses(self, "mismatch", compose.verify, stripped, [blob("samples/distance.web")], USES)

    def test_trace_critic(self):
        text = path(EN["traces"][0]["path"]).read_text("ascii")
        refuses(self, "unknown_critic", trace.parse, text.replace(MAE, "0" * 64))
        refuses(self, "unknown_critic", trace.record, [blob(p) for p in EN["traces"][0]["steps"]], USES[0][1], KLINES, "0" * 64)


class Cli(unittest.TestCase):
    def test_png_target_by_magic(self):
        with tempfile.TemporaryDirectory() as d:
            q = Path(d, "SRC.PNG")
            q.write_bytes(path("samples/coffee-64.png").read_bytes())
            want = compose.luma_target(web.read_png(path("samples/coffee-64.png")))
            self.assertEqual(compose.load_target(q).tobytes(), want.tobytes())

    def test_unknown_critic_flag(self):
        for fn, argv in [(compose.main, ["grow", "x.png", "x.web", "--critic", "psnr"]), (trace.main, ["run", "t", "x.png", "x.web", "--critic", "psnr"])]:
            with redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(fn(argv), 1)
            self.assertIn("unknown_critic", err.getvalue())

    def test_verify_with_npy_targets(self):
        with tempfile.TemporaryDirectory() as d:
            ts = []
            for i, (_, t) in enumerate(USES):
                ts.append(str(Path(d, f"t{i}.npy")))
                np.save(ts[-1], t, allow_pickle=False)
            k = EN["kline"][0]
            uses = sum((["--use", ts[i], str(path(u["input"]))] for i, u in enumerate(EN["uses"])), [])
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(compose.main(["verify", str(path(k["path"])), "--stages", *[str(path(p)) for p in k["stages"]], *uses]), 0)
            self.assertEqual(out.getvalue().strip(), k["head"])
            r = EN["traces"][0]
            kl = ["--kline", str(path(k["path"])), ts[0], str(path(EN["uses"][0]["input"])), ts[1], str(path(EN["uses"][1]["input"]))]
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(trace.main(["verify", str(path(r["path"])), ts[0], *[str(path(p)) for p in r["steps"]], *kl]), 0)
            self.assertEqual(out.getvalue().strip(), r["trace_head"])
            Path(d, "bad.npy").write_bytes(b"x")
            refuses(self, "shape_mismatch", compose.load_target, Path(d, "bad.npy"))
            np.save(Path(d, "f.npy"), np.zeros((4, 4, 1)), allow_pickle=False)
            refuses(self, "shape_mismatch", compose.load_target, Path(d, "f.npy"))


if __name__ == "__main__":
    unittest.main()
