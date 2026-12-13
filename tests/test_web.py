import hashlib
import json
import os
import re
from fractions import Fraction
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ref"))
import web  # noqa: E402

PINS = json.loads(Path(ROOT, "web.json").read_text())


def path(p):
    return os.path.join(ROOT, p)


def graph(doc):
    """(arrow, absolute target) for every link in a document's ## Graph section."""
    text = Path(path(doc)).read_text(encoding="utf-8").split("\n## Graph\n", 1)
    section = text[1].split("\n## ", 1)[0] if len(text) == 2 else ""
    base = os.path.dirname(path(doc))
    return [(m[0], os.path.normpath(os.path.join(base, m[1]))) for m in re.findall(r"^- ([→←]) \[[^\]]*\]\(([^)]+)\)", section, re.M)]


class Exact(unittest.TestCase):
    def test_sine_table(self):
        t = web.sine_table()
        n = 1 << web.SINE_BITS
        self.assertEqual(len(t), n + 1)
        self.assertEqual([t[0], t[n // 4], t[n // 2], t[3 * n // 4], t[n]], [0, 1 << 30, 0, -(1 << 30), 0])
        k = np.arange(n + 1)
        self.assertLessEqual(int(np.abs(t - np.round(np.sin(2 * np.pi * k / n) * 2.0**30)).max()), 1)

    def test_sin_is_odd_and_close(self):
        z = np.array([0, 1, -1, 1 << 30, -(1 << 30), 3373259426, 7 << 40, -(7 << 40)], np.int64)
        s = web.exact_sin(z)
        self.assertLessEqual(int(np.abs(s[[2, 4, 7]] + s[[1, 3, 6]]).max()), 2)
        self.assertLess(float(np.abs(s / 2.0**30 - np.sin(z / 2.0**30)).max()), 1e-8)

    def test_axis(self):
        for n in (2, 3, 64, 256):
            a = web.exact_axis(n)
            self.assertEqual((a[0], a[-1]), (-(1 << 30), 1 << 30))
            self.assertTrue(np.array_equal(a, -a[::-1]))

    def test_matmul_is_exact(self):
        rng = np.random.default_rng(0)
        h = rng.integers(-(1 << 30), 1 << 30, (5, 64), dtype=np.int64)
        w = (rng.standard_normal((64, 3)).astype(np.float16).astype(np.float64) * 2.0**24).astype(np.int64)
        got = web.exact_matmul(h, w)
        for i in range(5):
            for j in range(3):
                hi = sum(int(h[i, k]) * (int(w[k, j]) >> 24) for k in range(64))
                lo = sum(int(h[i, k]) * (int(w[k, j]) & ((1 << 24) - 1)) for k in range(64))
                self.assertEqual(int(got[i, j]), hi + ((lo + (1 << 23)) >> 24))

    def test_levels_round_half_even(self):
        q = 1 << 30
        self.assertEqual(list(web.exact_levels(np.array([-2 * q, -q, q, 2 * q], np.int64))), [0, 0, 255, 255])
        y = np.random.default_rng(0).integers(-q - 99, q + 99, 2000, dtype=np.int64)
        want = [min(255, max(0, round(Fraction((int(v) + q) * 255, 1 << 31)))) for v in y]
        self.assertEqual(list(web.exact_levels(y)), want)

    def test_matches_binary64_on_samples(self):
        for s in PINS["webs"]:
            blob = Path(path(s["path"])).read_bytes()
            with self.subTest(sample=s["path"]):
                self.assertTrue(np.array_equal(web.exact_decode(blob), web.decode(blob)))

    def test_exact_decode_ranks_and_channels(self):
        rng = np.random.default_rng(4)
        for grid in ((3,), (2, 3, 2)):
            for channels in (2, 4):
                with self.subTest(grid=grid, channels=channels):
                    params = [rng.normal(0, 0.1, shape) for shape in web.shapes(len(grid), channels, 4)]
                    blob = web.pack(grid, channels, 4, 30, params)
                    levels = web.exact_decode(blob)
                    self.assertEqual(levels.shape, (*grid, channels))
                    self.assertEqual(levels.dtype, np.uint8)

    def test_exact_decode_is_a_copy(self):
        blob = Path(path("samples/astronaut-64.web")).read_bytes()
        a = web.exact_decode(blob)
        a[0, 0, 0] ^= 1
        self.assertFalse(np.array_equal(a, web.exact_decode(blob)))


class Samples(unittest.TestCase):
    def test_pinned_webs(self):
        for w in PINS["webs"]:
            blob = Path(path(w["path"])).read_bytes()
            media = web.read_media(path(w["media"]["path"]))
            self.assertEqual(web.root(blob), w["root"])  # W3
            self.assertEqual(len(blob), w["bytes"])
            self.assertEqual(hashlib.sha256(Path(path(w["media"]["path"])).read_bytes()).hexdigest(), w["media"]["sha256"])  # W5
            self.assertLess(abs(web.psnr(web.decode(blob), media) - w["psnr"]), 0.01)  # W4
            self.assertTrue(np.array_equal(web.decode(blob), web.decode(blob)))  # W2

    def test_header_matches_pin(self):
        for w in PINS["webs"]:
            u = web.unpack(Path(path(w["path"])).read_bytes())
            h = w["header"]
            self.assertEqual((list(u["grid"]), u["d_out"], u["hidden"], u["omega0"]), (h["grid"], h["channels"], h["hidden"], h["omega0"]))


class Format(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.params = [rng.normal(0, 0.3, s) for s in web.shapes(2, 3, 8)]
        self.blob = web.pack((5, 7), 3, 8, 30, self.params)

    def refused(self, blob, code):
        with self.assertRaises(web.Refusal) as ctx:
            web.unpack(blob)
        self.assertEqual(ctx.exception.code, code)

    def test_canonical(self):  # W1
        u = web.unpack(self.blob)
        self.assertEqual(web.pack(u["grid"], u["d_out"], u["hidden"], u["omega0"], u["params"]), self.blob)
        self.assertEqual(len(self.blob), 12 + 2 * 2 + 2 * (2 * 8 + 8 + 64 + 8 + 24 + 3))
        self.assertEqual(web.decode(self.blob).shape, (5, 7, 3))

    def test_refusals(self):
        self.refused(b"nope" + self.blob[4:], "bad_magic")
        self.refused(self.blob[:-1], "truncated")
        self.refused(self.blob + b"\x00", "trailing_bytes")
        self.refused(self.blob[:4] + b"\x02" + self.blob[5:], "bad_header")
        self.refused(self.blob[:-2] + struct.pack("<e", float("nan")), "bad_weight")
        self.refused(self.blob[:-2] + b"\x00\x80", "bad_weight")  # negative zero
        self.refused(b"\x00" * (web.MAX_BYTES + 1), "too_large")
        for channels in (0, 5):
            bad = bytearray(self.blob)
            bad[12] = channels
            self.refused(bytes(bad), "bad_header")

    def test_unpack_accepts_two_and_four_channels(self):
        for channels in (2, 4):
            with self.subTest(channels=channels):
                params = [np.zeros(s) for s in web.shapes(2, channels, 8)]
                blob = web.pack((5, 7), channels, 8, 30, params)
                self.assertEqual(web.unpack(blob)["d_out"], channels)

    def test_negative_zero_dropped(self):
        p = [np.zeros_like(x) - 0.0 for x in self.params]
        web.unpack(web.pack((5, 7), 3, 8, 30, p))

    def test_overflow_refused(self):
        p = [x.copy() for x in self.params]
        p[0][0, 0] = 1e6
        with self.assertRaises(web.Refusal) as ctx:
            web.pack((5, 7), 3, 8, 30, p)
        self.assertEqual(ctx.exception.code, "bad_weight")

    def test_pack_refuses_unreadable_header(self):
        for grid, omega0 in (((1, 7), 30), ((5, 7), 256), ((70000, 2), 30)):
            p = [np.zeros(s) for s in web.shapes(2, 3, 8)]
            with self.assertRaises(web.Refusal) as ctx:
                web.pack(grid, 3, 8, omega0, p)
            self.assertEqual(ctx.exception.code, "bad_header")

    def test_decode_chunks_match(self):
        whole = web.decode(self.blob)
        old, web.DECODE_ROWS = web.DECODE_ROWS, 4
        try:
            self.assertTrue(np.array_equal(web.decode(self.blob), whole))
        finally:
            web.DECODE_ROWS = old


class Media(unittest.TestCase):
    def test_without_alpha(self):
        rgba = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
        gray_alpha = np.arange(12, dtype=np.uint8).reshape(2, 3, 2)
        rgb = rgba[..., :3]
        gray = gray_alpha[..., :1]
        self.assertTrue(np.array_equal(web.without_alpha(rgba, 3), rgb))
        self.assertTrue(np.array_equal(web.without_alpha(gray_alpha, 1), gray))
        self.assertIs(web.without_alpha(rgb, 3), rgb)

    def test_png_round_trip(self):
        rng = np.random.default_rng(2)
        with tempfile.TemporaryDirectory() as d:
            for channels, ctype in ((1, 0), (2, 4), (3, 2), (4, 6)):
                with self.subTest(channels=channels):
                    f = os.path.join(d, f"{channels}.png")
                    img = rng.integers(0, 256, (6, 9, channels), dtype=np.uint8)
                    web.write_png(f, img)
                    self.assertTrue(np.array_equal(web.read_png(f), img))
                    self.assertTrue(np.array_equal(web.read_media(f), img))
                    self.assertEqual(Path(f).read_bytes()[25], ctype)
            f = os.path.join(d, "broken.png")
            web.write_png(f, rng.integers(0, 256, (6, 9, 3), dtype=np.uint8))
            data = Path(f).read_bytes()
            for cut in (12, len(data) // 2, len(data) - 20):
                Path(f).write_bytes(data[:-cut])
                with self.assertRaises(web.Refusal) as ctx:
                    web.read_png(f)
                self.assertEqual(ctx.exception.code, "bad_media")

    def test_read_media_detects_png_by_magic(self):
        media = np.arange(6 * 7 * 2, dtype=np.uint8).reshape(6, 7, 2)
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "media.data")
            web.write_png(f, media)
            self.assertTrue(np.array_equal(web.read_media(f), media))

    def test_read_media_npy_refusals(self):
        invalid = [
            np.zeros((3, 4, 1), dtype=np.float32),
            np.zeros((2, 2, 2, 2, 1), dtype=np.uint8),
            np.zeros((2, 3, 5), dtype=np.uint8),
            np.zeros((1, 3, 1), dtype=np.uint8),
        ]
        with tempfile.TemporaryDirectory() as d:
            for i, media in enumerate(invalid):
                with self.subTest(shape=media.shape, dtype=media.dtype):
                    f = os.path.join(d, f"{i}.npy")
                    np.save(f, media, allow_pickle=False)
                    with self.assertRaises(web.Refusal) as ctx:
                        web.read_media(f)
                    self.assertEqual(ctx.exception.code, "bad_media")

    def test_shrink_refuses_bad_factor(self):
        img = np.zeros((4, 4, 3), dtype=np.uint8)
        for factor in (0, -2, 3):
            with self.assertRaises(web.Refusal) as ctx:
                web.shrink(img, factor)
            self.assertEqual(ctx.exception.code, "bad_media")

    def test_encode_small(self):
        img = np.random.default_rng(3).integers(0, 256, (8, 8, 1), dtype=np.uint8)
        blob = web.encode(img, hidden=16, steps=200)
        self.assertEqual(web.decode(blob).shape, img.shape)
        self.assertGreater(web.psnr(web.decode(blob), img), 10.0)

    def test_encode_rank_one_and_three(self):
        rng = np.random.default_rng(5)
        for shape in ((8, 1), (2, 3, 4, 3)):
            with self.subTest(shape=shape):
                media = rng.integers(0, 256, shape, dtype=np.uint8)
                blob = web.encode(media, hidden=4, steps=2)
                self.assertEqual(web.decode(blob).shape, media.shape)


class Cli(unittest.TestCase):
    def test_check_legacy_web_against_alpha_source(self):
        self.assertEqual(web.main([
            "check",
            "samples/astronaut-64.web",
            "samples/astronaut-64-rgba.png",
            "--min-psnr",
            "31",
        ]), 0)

    def test_check_root_mismatch(self):
        w = PINS["webs"][0]
        rc = web.main(["check", path(w["path"]), path(w["media"]["path"]), "--root", "0" * 64])
        self.assertEqual(rc, 1)
        rc = web.main(["check", path(w["path"]), path(w["media"]["path"]), "--root", w["root"], "--min-psnr", "30"])
        self.assertEqual(rc, 0)

    def test_encode_refuses_existing_output(self):
        w = PINS["webs"][0]
        before = Path(path(w["path"])).read_bytes()
        rc = web.main(["encode", path(w["media"]["path"]), path(w["path"]), "--steps", "1"])
        self.assertEqual(rc, 1)
        self.assertEqual(Path(path(w["path"])).read_bytes(), before)

    def test_encode_and_check_accept_npy(self):
        media = np.random.default_rng(8).integers(0, 256, (8, 1), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as d:
            source = os.path.join(d, "line.npy")
            output = os.path.join(d, "line.web")
            np.save(source, media, allow_pickle=False)
            self.assertEqual(web.main(["encode", source, output, "--hidden", "4", "--steps", "2"]), 0)
            self.assertEqual(web.main(["check", output, source]), 0)

    def test_decode_writes_png_for_2d_grids_and_npy_otherwise(self):
        with tempfile.TemporaryDirectory() as d:
            blob = web.pack((4, 5), 4, 4, 30, [np.zeros(s) for s in web.shapes(2, 4, 4)])
            web_path = os.path.join(d, "rgba.web")
            Path(web_path).write_bytes(blob)
            png_path = os.path.join(d, "rgba.png")
            self.assertEqual(web.main(["decode", web_path, png_path]), 0)
            self.assertTrue(np.array_equal(web.read_media(png_path), web.decode(blob)))

            line = web.pack((5,), 1, 4, 30, [np.zeros(s) for s in web.shapes(1, 1, 4)])
            line_path = os.path.join(d, "line.web")
            Path(line_path).write_bytes(line)
            npy_path = os.path.join(d, "line.npy")
            self.assertEqual(web.main(["decode", line_path, npy_path]), 0)
            self.assertTrue(np.array_equal(np.load(npy_path, allow_pickle=False), web.decode(line)))
            upper_npy_path = os.path.join(d, "line.NPY")
            self.assertEqual(web.main(["decode", line_path, upper_npy_path]), 0)
            self.assertTrue(np.array_equal(np.load(upper_npy_path, allow_pickle=False), web.decode(line)))
            self.assertFalse(Path(upper_npy_path + ".npy").exists())
            png_path = os.path.join(d, "line.png")
            self.assertEqual(web.main(["decode", line_path, png_path]), 1)
            self.assertFalse(Path(png_path).exists())
            self.assertFalse(Path(png_path + ".npy").exists())
            dat_path = os.path.join(d, "x.dat")
            self.assertEqual(web.main(["decode", line_path, dat_path]), 1)
            self.assertFalse(Path(dat_path).exists())
            self.assertFalse(Path(dat_path + ".npy").exists())


class Index(unittest.TestCase):
    def test_graph_links_are_mutual(self):
        for doc in subprocess.run(["git", "ls-files", "*.md"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split():
            for arrow, target in graph(doc):
                with self.subTest(doc=doc, target=target):
                    self.assertTrue(os.path.isfile(target))
                    back = {"→": "←", "←": "→"}[arrow]
                    self.assertIn((back, os.path.normpath(path(doc))), graph(os.path.relpath(target, ROOT)))

    def test_og_checksum(self):  # W8
        text = Path(path("ooc/web.og")).read_text(encoding="utf-8")
        lines = text.split("\n")
        claimed = [l for l in lines if l.startswith("checksum: sha256:")][0].split("sha256:")[1]
        body = "\n".join(l for l in lines if not l.startswith("checksum:"))
        self.assertEqual(hashlib.sha256(body.encode()).hexdigest(), claimed)


if __name__ == "__main__":
    unittest.main()
