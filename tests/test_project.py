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
import deep  # noqa: E402
import dna  # noqa: E402
import port  # noqa: E402
import project  # noqa: E402
import tensor  # noqa: E402
import tune  # noqa: E402
import web  # noqa: E402

PINS = json.loads(Path(ROOT, "web.json").read_text())
VIEWS = PINS["views"]


def path(p):
    return Path(ROOT, p)


def refuses(test, code, fn, *args, **kw):
    with test.assertRaises(web.Refusal) as e:
        fn(*args, **kw)
    test.assertEqual(e.exception.code, code)


def bounds(rec):
    return rec["descriptor"].split(" bounds=")[1].split(" ")[0]


class Samples(unittest.TestCase):  # V1, V2
    def test_pinned_views(self):
        self.assertFalse(VIEWS["exact"])
        for rec in VIEWS["records"]:
            with self.subTest(view=rec["name"]):
                src = project.load(path(rec["source"]["path"]))
                self.assertEqual(hashlib.sha256(path(rec["source"]["path"]).read_bytes()).hexdigest(), rec["source"]["sha256"])
                self.assertEqual([str(src.dtype), list(src.shape)], [rec["source"]["dtype"], rec["source"]["shape"]])
                desc = project.descriptor(src.shape, rec["d"], bounds(rec))
                self.assertEqual(desc, rec["descriptor"])
                self.assertEqual(project.view_id(desc), rec["view"])
                grid = project.project(src, rec["d"], bounds(rec))
                self.assertEqual(list(grid.shape), rec["grid"] + [rec["d"]])
                self.assertEqual(project.levels_root(grid), rec["levels"])
                blob = path(rec["web"]["path"]).read_bytes()
                self.assertEqual(project.check(blob, grid, rec["web"]["root"]), (rec["web"]["root"], rec["web"]["bytes"], rec["web"]["psnr"]))
                u = web.unpack(blob)
                self.assertEqual((u["grid"], u["d_out"], u["hidden"], u["omega0"]), (tuple(rec["grid"]), rec["d"], rec["web"]["hidden"], rec["web"]["omega0"]))
                self.assertEqual(web.pack(u["grid"], u["d_out"], u["hidden"], u["omega0"], u["params"]), blob)
                self.assertLessEqual(len(blob), web.MAX_BYTES)

    def test_deterministic(self):
        rec = VIEWS["records"][0]
        src = project.load(path(rec["source"]["path"]))
        a, b = project.project(src, 1, bounds(rec)), project.project(src.copy(), 1, bounds(rec))
        self.assertEqual(a.tobytes(), b.tobytes())
        lo, hi = Fraction(-1), Fraction(1)
        want = [round((Fraction(float(x)) - lo) * 255 / (hi - lo)) for x in src.ravel()]
        self.assertEqual(a.ravel().tolist(), want)


class Rule(unittest.TestCase):
    @unittest.skipUnless(np.finfo(np.longdouble).nmant > 52, "longdouble is binary64 here")
    def test_extended_precision_exact(self):
        x = np.array([1, 1 + np.longdouble(2) ** -60, 1 + np.longdouble(2) ** -59], np.longdouble)
        self.assertEqual(project.project(x).ravel().tolist(), [0, 128, 255])

    def test_half_even(self):
        g = project.project(np.array([0, 1, 3, 5, 510]), 1, "0,510")
        self.assertEqual(g.ravel().tolist(), [0, 0, 2, 2, 255])  # 0.5 -> 0, 1.5 -> 2, 2.5 -> 2
        self.assertEqual(project.project(np.array([0.1, 0.2, 0.3]), 1, "0.1,0.3").ravel().tolist(), [0, 128, 255])

    def test_inverted_bounds(self):
        x = np.array([-1.0, 0.0, 1.0, 0.5])
        self.assertEqual(project.project(x, 1, "1,-1").ravel().tolist(), [255, 128, 0, 64])
        self.assertEqual(project.project(x, 1, "maxmin").ravel().tolist(), [255, 128, 0, 64])
        self.assertEqual(project.project(x, 1, "minmax").ravel().tolist(), [0, 128, 255, 191])

    def test_ranks_and_channels(self):
        self.assertEqual(project.project(np.arange(10.0), 1).shape, (10, 1))
        self.assertEqual(project.project(np.arange(24.0).reshape(2, 3, 4), 1).shape, (2, 3, 4, 1))
        self.assertEqual(project.project(np.arange(12).reshape(2, 3, 2), 2).shape, (2, 3, 2))
        self.assertEqual(project.project(np.arange(18).reshape(2, 3, 3), 3).shape, (2, 3, 3))
        self.assertEqual(project.project(np.arange(48).reshape(2, 3, 2, 4), 4).shape, (2, 3, 2, 4))
        self.assertEqual(project.project(np.arange(10, dtype=np.float16), 1).dtype, np.uint8)

    def test_descriptor(self):
        self.assertEqual(project.descriptor((32, 32), 1, "-1,1"), "project-view/1 shape=32x32 d=1 bounds=-1,1 quant=half-even")
        self.assertEqual(project.descriptor((4, 4, 3), 3, "0.5,2"), "project-view/1 shape=4x4x3 d=3 bounds=0.5,2 quant=half-even")


class Refusals(unittest.TestCase):  # V3
    def test_values(self):
        for bad in [np.array([0.0, np.nan]), np.array([0.0, np.inf]), np.array([0.0, -np.inf]), np.array([1.0, 1.0]),
                    np.array([True, False]), np.array(["a", "b"]), np.array([1 + 1j, 2j])]:
            with self.subTest(bad=bad):
                refuses(self, "bad_view", project.project, bad)
        refuses(self, "bad_view", project.project, np.array([0.0, 2.0]), 1, "0,1")

    def test_shapes(self):
        for a, d in [(np.float64(1.0), 1), (np.zeros((2, 2, 2, 2)), 1), (np.zeros((1, 4)), 1), (np.zeros((4, 4, 2)), 3),
                     (np.zeros((4, 3)), 2), (np.zeros((3,)), 3), (np.zeros((65536,)), 1), (np.zeros((2, 2)), 0), (np.zeros((2, 2, 5)), 5)]:
            with self.subTest(shape=np.shape(a), d=d):
                refuses(self, "bad_view", project.project, a, d)

    def test_bounds(self):
        for b in ["1,1", "0", "0,1,2", "1e3,2", "nan,1", "-0,1", "01,2", "0.50,1", "0.,1", " 0,1", "inf,1"]:
            with self.subTest(bounds=b):
                refuses(self, "bad_view", project.descriptor, (4,), 1, b)

    def test_load(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "obj.npy")
            np.save(p, np.array([{"a": 1}], dtype=object), allow_pickle=True)
            refuses(self, "bad_view", project.load, p)
            Path(d, "junk.npy").write_bytes(b"not npy")
            refuses(self, "bad_view", project.load, Path(d, "junk.npy"))

    def test_check(self):
        rec = VIEWS["records"][0]
        blob = path(rec["web"]["path"]).read_bytes()
        grid = project.project(project.load(path(rec["source"]["path"])), 1, bounds(rec))
        refuses(self, "root_mismatch", project.check, blob, grid, "0" * 64)
        refuses(self, "shape_mismatch", project.check, blob, grid[:16])
        refuses(self, "below_fidelity", project.check, blob, grid, None, 99.0)
        p = web.psnr(web.exact_decode(blob), grid)
        self.assertEqual(project.check(blob, grid, None, p)[2], round(p, 2))
        refuses(self, "below_fidelity", project.check, blob, grid, None, p + 1e-9)


class Readers(unittest.TestCase):  # V4: a view web is an ordinary web1
    def setUp(self):
        self.rec = VIEWS["records"][0]
        self.blob = path(self.rec["web"]["path"]).read_bytes()

    def test_dna(self):
        self.assertEqual(dna.decipher(dna.encipher(self.blob)), self.blob)

    def test_tensor_map(self):
        m = tensor.of_web(self.blob)
        self.assertEqual(tensor.to_web(m), self.blob)

    def test_deep_first_stage(self):
        stage = path("samples/distance.web").read_bytes()
        outs = deep.compose([self.blob, stage])
        self.assertEqual(outs[0].tobytes(), web.exact_decode(self.blob).tobytes())
        self.assertEqual(outs[1].shape, (32, 32, 1))

    def test_port_edge(self):
        stage = path("samples/distance.web").read_bytes()
        iface = hashlib.sha256(stage).digest()
        src = web.exact_decode(self.blob)
        levels = deep._apply_stage(web.unpack(stage), src)
        e = port.make_edge(bytes.fromhex(self.rec["web"]["root"]), iface, 1, levels.tobytes())
        self.assertEqual(port.replay(e, src, {iface: stage}).tobytes(), levels.tobytes())

    def test_lora_merge(self):
        tr = tune.Trainer.lora(self.blob, rank=2, seed=0)
        merged = tune.merge(self.blob, tr.save_adapter())
        self.assertEqual(merged, self.blob)  # up starts at zero: the merge is the base


class Cli(unittest.TestCase):
    def test_check_and_grid(self):
        rec = VIEWS["records"][0]
        args = [str(path(rec["source"]["path"])), f"--bounds={bounds(rec)}"]
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(project.main(["check", args[0], str(path(rec["web"]["path"])), args[1], "--root", rec["web"]["root"], "--levels", rec["levels"]]), 0)
        self.assertIn(rec["view"], out.getvalue())
        with tempfile.TemporaryDirectory() as d:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(project.main(["grid", args[0], str(Path(d, "g.npy")), args[1]]), 0)
                self.assertEqual(project.main(["grid", args[0], str(Path(d, "g.npy")), args[1]]), 1)
            self.assertEqual(project.levels_root(np.load(Path(d, "g.npy"))), rec["levels"])


if __name__ == "__main__":
    unittest.main()
