import hashlib
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ref"))
import compose  # noqa: E402
import deep  # noqa: E402
import surface  # noqa: E402
import tensor  # noqa: E402
import web  # noqa: E402

PINS = json.loads(Path(ROOT, "web.json").read_text())
SURF = PINS["surfaces"]


def path(p):
    return Path(ROOT, p)


def blob(p):
    return path(p).read_bytes()


def refuses(test, code, fn, *args, **kw):
    with test.assertRaises(web.Refusal) as e:
        fn(*args, **kw)
    test.assertEqual(e.exception.code, code)


ASTRO_W = blob("samples/astronaut-64.web")
ASTRO_PNG = web.read_png(path("samples/astronaut-64.png"))
COFFEE_W = blob("samples/coffee-64.web")
COFFEE_PNG = web.read_png(path("samples/coffee-64.png"))
LUMA_W = blob("samples/luma.web")
CURVE_W = blob("samples/astronaut-64.curve.web")
ADAPTER_B = blob("samples/astronaut-64.r8.adapter.tmap")
BLEND_W = surface.blend_stage(0.5)


class Dah2Vectors(unittest.TestCase):
    """I1: exact byte-for-byte parity with wetwareorg/catalog/systems/dah-2.md (%og-dah/1)."""

    def test_bottom_and_join_transition(self):
        self.assertEqual(
            surface.Dah().root(),
            "d5f6fab4aca71bb31d7b24f08f7a97ae204acc8a9248b030a646af2a416d329f",
        )
        v0 = surface.Vertex("hgnc:3236", 0, "193b3f8cdbe37f8b79511cc1f67f611fe351ca1e12bc1bbd564e972aab056dd1")
        v1 = surface.Vertex("ensembl:ENSG00000146648", 1, "6bd86373e637bdd321baca839b40d7dbebbb6e82eb065e5a02d8550a3dbf7cb9")
        v2 = surface.Vertex("uniprot:P00533", 2, "3d49f41a55b06f3b524a6c970e7b2757f0e93578eb67c7a65a9fd5dcb9658ac6")
        self.assertEqual(v0.vid, "8fa7f4e52e997882d76662208c54f7af8081e521d25d3aaca1a4734498406424")
        self.assertEqual(v1.vid, "32f315e90cd3693baf81c3da69d40125cf571d7896e689a23834fe4f79892ef7")
        self.assertEqual(v2.vid, "f019895a9c767f56551061cf29815b8a17c7b0ca4046f01baecec06c7e184593")

        e0 = surface.Hyperedge("same-as", (v0.vid,), (v1.vid,), surface.ZERO32)
        e1 = surface.Hyperedge("supports", (v1.vid, v0.vid), (v2.vid,), surface.ZERO32)
        self.assertEqual(e0.eid, "e89d92c5766bb906b4ad2a45dfe2e5c9f9ca513c18b0c1e05db6ccbb6e368044")
        self.assertEqual(e1.eid, "b2c26d67b05f4021a9bca38943a40f835701978594da9b6f5aa81f1dbec3ee46")

        g1, delta = surface.Dah(), surface.Dah()
        g1.add_vertex(v0)
        g1.add_vertex(v1)
        g1.add_edge(e0)
        for v in (v0, v1, v2):
            delta.add_vertex(v)
        delta.add_edge(e1)

        self.assertEqual(g1.root(), "18e3b9b712bd8d90c353a413a57827c09080f24ab880b1d153a8644da8598801")
        self.assertEqual(delta.root(), "ceb1a9319466751727c3ec27a80a7c2f93f1d89c94c2097bc058640de5cd72f0")
        self.assertEqual(g1.join(delta).root(), "4a441742e099408526f30bc3ee9cd057996a066616b9936c72725db90f7720c2")

        ox_b = surface.ox(1, g1, delta)
        self.assertEqual(len(ox_b), 112)
        self.assertEqual(
            ox_b.hex(),
            "000000020000000118e3b9b712bd8d90c353a413a57827c09080f24ab880b1d153a8644da8598801"
            "ceb1a9319466751727c3ec27a80a7c2f93f1d89c94c2097bc058640de5cd72f0"
            "4a441742e099408526f30bc3ee9cd057996a066616b9936c72725db90f7720c2"
            "0000000000000002",
        )
        self.assertEqual(
            hashlib.sha256(ox_b).hexdigest(),
            "432fd071f70da21b6e2237843b2266da4a9abb5d4b0c0858898df0396622b236",
        )

    def test_many_to_many_hyperedge_not_pairwise(self):
        s0 = surface.Vertex("hyper:s0", 0, surface.ZERO32)
        s1 = surface.Vertex("hyper:s1", 0, surface.ZERO32)
        t0 = surface.Vertex("hyper:t0", 1, surface.ZERO32)
        t1 = surface.Vertex("hyper:t1", 1, surface.ZERO32)
        d = surface.Dah()
        for v in (s0, s1, t0, t1):
            d.add_vertex(v)
        he = surface.Hyperedge("binds", (s0.vid, s1.vid), (t0.vid, t1.vid), surface.ZERO32)
        self.assertEqual(he.eid, "3d79cef8e549f344df5030b9d286f6d52befda4c9fed09a601f94e73b42a0013")
        d.add_edge(he)
        self.assertEqual(d.root(), "a6b5198c492aaffa63a0415220be9685b347faf61aff76337e3658e1883feec6")

        pw = surface.Dah()
        for v in (s0, s1, t0, t1):
            pw.add_vertex(v)
        for s in (s0, s1):
            for t in (t0, t1):
                pw.add_edge(surface.Hyperedge("binds", (s.vid,), (t.vid,), surface.ZERO32))
        self.assertEqual(pw.root(), "859a5aaac89fc7f2aa3bba472e61510a6874ba7e20530374a43647b7618b7659")
        self.assertNotEqual(d.root(), pw.root())


class SemilatticeLaws(unittest.TestCase):
    """I2: join-semilattice laws and D1-D4 refusals."""

    def test_join_associative_commutative_idempotent(self):
        a, b, c = surface.Dah(), surface.Dah(), surface.Dah()
        va = a.add_vertex(surface.Vertex("a", 0, "11" * 32))
        vb = b.add_vertex(surface.Vertex("b", 1, "22" * 32))
        vc = c.add_vertex(surface.Vertex("c", 2, "33" * 32))
        b.add_vertex(surface.Vertex("a", 0, "11" * 32))
        b.add_edge(surface.Hyperedge("step", (va,), (vb,)))
        c.add_vertex(surface.Vertex("b", 1, "22" * 32))
        c.add_edge(surface.Hyperedge("step", (vb,), (vc,)))

        self.assertEqual(a.join(b).root(), b.join(a).root())
        self.assertEqual(a.join(b).join(c).root(), a.join(b.join(c)).root())
        self.assertEqual(b.join(b).root(), b.root())
        self.assertEqual(b.join(surface.Dah()).root(), b.root())

    def test_d1_to_d4_refusals(self):
        d = surface.Dah()
        v0 = d.add_vertex(surface.Vertex("r0", 0, "11" * 32))
        v1a = d.add_vertex(surface.Vertex("r1a", 1, "22" * 32))
        v1b = d.add_vertex(surface.Vertex("r1b", 1, "33" * 32))

        refuses(self, "empty_sources", d.add_edge, surface.Hyperedge("e", (), (v1a,)))
        refuses(self, "empty_targets", d.add_edge, surface.Hyperedge("e", (v0,), ()))
        refuses(self, "unknown_vertex", d.add_edge, surface.Hyperedge("e", ("ff" * 32,), (v1a,)))
        refuses(self, "unknown_vertex", d.add_edge, surface.Hyperedge("e", (v0,), ("ff" * 32,)))
        refuses(self, "rank_violation", d.add_edge, surface.Hyperedge("e", (v1a,), (v1b,)))
        refuses(self, "rank_violation", d.add_edge, surface.Hyperedge("e", (v1a,), (v0,)))
        hi, lo = (v1a, v1b) if v1a > v1b else (v1b, v1a)
        refuses(self, "unsorted_or_dup", d.add_edge, surface.Hyperedge("e", (hi, lo), (v0,)))
        refuses(self, "unsorted_or_dup", d.add_edge, surface.Hyperedge("e", (v0, v0), (v1a,)))


class Interaction(unittest.TestCase):
    """I3: arbitrary UAT interaction evaluation in Q30 integers."""

    def test_unary_interact_matches_deep_stage(self):
        astro_levels = web.exact_decode(ASTRO_W)
        got = surface.interact(astro_levels, None, LUMA_W)
        want = deep.compose([ASTRO_W, LUMA_W])[-1]
        self.assertTrue(np.array_equal(got, want))

    def test_binary_state_action_interact(self):
        luma_levels = deep.compose([ASTRO_W, LUMA_W])[-1]
        act_vec = np.array([192], dtype=np.uint8)
        act_grid = np.full_like(luma_levels, 192)
        out_vec = surface.interact(luma_levels, act_vec, BLEND_W)
        out_grid = surface.interact(luma_levels, act_grid, BLEND_W)
        self.assertEqual(out_vec.shape, luma_levels.shape)
        self.assertTrue(np.array_equal(out_vec, out_grid))
        # Blend stage shifts mean toward 192
        self.assertGreater(float(out_vec.mean()), float(luma_levels.mean()))

    def test_interact_refusals(self):
        luma_levels = deep.compose([ASTRO_W, LUMA_W])[-1]
        refuses(self, "bad_stage", surface.interact, luma_levels, None, BLEND_W)
        refuses(self, "shape_mismatch", surface.interact, luma_levels, np.zeros((4, 4, 1), np.uint8), BLEND_W)


class GeneratorVsCritic(unittest.TestCase):
    """I4: untrusted Gödel Generator %vs% deterministic von Neumann Critic."""

    def _init_dah(self):
        d = surface.Dah()
        a = d.add_vertex(surface.Vertex(f"web:{web.root(ASTRO_W)[:16]}", 0, web.root(ASTRO_W)))
        c = d.add_vertex(surface.Vertex(f"web:{web.root(COFFEE_W)[:16]}", 0, web.root(COFFEE_W)))
        return d, a, c

    def test_admits_valid_rewrite_compose_interact(self):
        init, astro_vid, _ = self._init_dah()

        p_rw = surface.Generator.propose_rewrite(init, astro_vid, ASTRO_W, ADAPTER_B, ASTRO_PNG)
        v_rw = surface.Critic.verify(init, p_rw)
        self.assertTrue(v_rw.admitted)
        self.assertEqual(len(v_rw.ox_bytes), 112)
        w_json = json.loads(v_rw.witness_json)
        self.assertEqual(w_json["observer_tag"], surface.OBSERVER_ROOT)

        p_cmp = surface.Generator.propose_compose(
            v_rw.next_dah, astro_vid, [ASTRO_W], [LUMA_W], target=compose.luma_target(ASTRO_PNG)
        )
        v_cmp = surface.Critic.verify(v_rw.next_dah, p_cmp)
        self.assertTrue(v_cmp.admitted)

        luma_levels = deep.compose([ASTRO_W, LUMA_W])[-1]
        luma_vid = list(p_cmp.delta.edges.values())[0].targets[0]
        p_int = surface.Generator.propose_interact(v_cmp.next_dah, luma_vid, luma_levels, np.array([192], np.uint8), BLEND_W)
        v_int = surface.Critic.verify(v_cmp.next_dah, p_int)
        self.assertTrue(v_int.admitted)
        self.assertEqual(v_int.max_rank, 2)

    def test_refuses_no_gain_and_tampered_witnesses(self):
        init, astro_vid, coffee_vid = self._init_dah()

        # Non-improving compose (astronaut curve lowers coffee luma PSNR 34.93 -> 34.42 dB)
        p_bad_gain = surface.Generator.propose_compose(
            init, coffee_vid, [COFFEE_W, LUMA_W], [CURVE_W], target=compose.luma_target(COFFEE_PNG)
        )
        refuses(self, "no_gain", surface.Critic.verify, init, p_bad_gain)

        # Non-improving rewrite (applying astronaut adapter against coffee target)
        p_bad_rw = surface.Generator.propose_rewrite(init, astro_vid, ASTRO_W, ADAPTER_B, COFFEE_PNG)
        refuses(self, "no_gain", surface.Critic.verify, init, p_bad_rw)

        # Tampered rewrite witness (merged_web swapped)
        p_tamper = surface.Generator.propose_rewrite(init, astro_vid, ASTRO_W, ADAPTER_B, ASTRO_PNG)
        p_tamper.witness["merged_web"] = COFFEE_W
        refuses(self, "mismatch", surface.Critic.verify, init, p_tamper)

        # Tampered base vertex root
        p_wrong_base = surface.Generator.propose_rewrite(init, astro_vid, ASTRO_W, ADAPTER_B, ASTRO_PNG)
        p_wrong_base.witness["base_web"] = COFFEE_W
        refuses(self, "root_mismatch", surface.Critic.verify, init, p_wrong_base)

        # Smuggled extra vertex in delta -> mismatch
        p_extra = surface.Generator.propose_rewrite(init, astro_vid, ASTRO_W, ADAPTER_B, ASTRO_PNG)
        p_extra.delta.add_vertex(surface.Vertex("rogue:deadbeef", 99, "aa" * 32))
        refuses(self, "mismatch", surface.Critic.verify, init, p_extra)

        # Compose input chain not bound to named source vertex -> root_mismatch
        p_unbound = surface.Generator.propose_compose(init, coffee_vid, [ASTRO_W], [LUMA_W], target=compose.luma_target(ASTRO_PNG))
        refuses(self, "root_mismatch", surface.Critic.verify, init, p_unbound)

        # Shallow web vertex with a custom id (not prefixed with "web:") still verifies compose
        custom_dah = surface.Dah()
        custom_vid = custom_dah.add_vertex(surface.Vertex("astronaut", 0, web.root(ASTRO_W)))
        p_custom = surface.Generator.propose_compose(
            custom_dah, custom_vid, [ASTRO_W], [LUMA_W], target=compose.luma_target(ASTRO_PNG)
        )
        self.assertTrue(surface.Critic.verify(custom_dah, p_custom).admitted)

        # Caller-owned objective overrides Generator's omitted target / fake witness media -> no_gain
        p_omit_target = surface.Generator.propose_compose(init, coffee_vid, [COFFEE_W, LUMA_W], [CURVE_W], target=None)
        refuses(self, "no_gain", surface.Critic.verify, init, p_omit_target, objective=compose.luma_target(COFFEE_PNG))
        p_fake_media = surface.Generator.propose_rewrite(init, astro_vid, ASTRO_W, ADAPTER_B, ASTRO_PNG)
        refuses(self, "no_gain", surface.Critic.verify, init, p_fake_media, objective=COFFEE_PNG)

        # Malformed witness raises Refusal("bad_surface") so play() continues without aborting
        p_bad_witness = surface.Proposal(kind="rewrite", delta=p_fake_media.delta, witness={})
        p_good = surface.Generator.propose_rewrite(init, astro_vid, ASTRO_W, ADAPTER_B, ASTRO_PNG)
        _, verdicts = surface.play(init, [p_bad_witness, p_good])
        self.assertFalse(verdicts[0].admitted)
        self.assertEqual(verdicts[0].refusal, "bad_surface")
        self.assertTrue(verdicts[1].admitted)

    def test_concurrent_generator_joins_commute(self):
        init, astro_vid, _ = self._init_dah()
        p_rw = surface.Generator.propose_rewrite(init, astro_vid, ASTRO_W, ADAPTER_B, ASTRO_PNG)
        p_cmp = surface.Generator.propose_compose(init, astro_vid, [ASTRO_W], [LUMA_W], target=compose.luma_target(ASTRO_PNG))
        v_rw = surface.Critic.verify(init, p_rw)
        v_cmp = surface.Critic.verify(init, p_cmp)

        g_ab = v_rw.next_dah.join(v_cmp.next_dah)
        g_ba = v_cmp.next_dah.join(v_rw.next_dah)
        self.assertEqual(g_ab.root(), g_ba.root())
        self.assertEqual(g_ab, g_ba)


class PinnedSampleAndFormat(unittest.TestCase):
    """I5 & I6: pinned sample replay, tmap1 view map, and surface1 grammar refusals."""

    def test_pinned_sample_replays(self):
        rec = SURF["records"][0]
        text = path(rec["path"]).read_text("ascii")
        self.assertEqual(hashlib.sha256(text.encode("ascii")).hexdigest(), rec["sha256"])

        dah, rounds, dah_r, mr = surface.parse(text)
        self.assertEqual(dah_r, rec["dah_root"])
        self.assertEqual(mr, rec["max_rank"])
        self.assertEqual(len(dah.vertices), rec["vertices"])
        self.assertEqual(len(dah.edges), rec["edges"])
        self.assertEqual([[k, vd] for k, vd, _ in rounds], rec["verdicts"])
        self.assertEqual(
            [None if ox_b is None else hashlib.sha256(ox_b).hexdigest() for _, _, ox_b in rounds],
            rec["ox_sha256"],
        )

        # Full replay from raw sample webs
        init = surface.Dah()
        astro_vid = init.add_vertex(surface.Vertex(f"web:{web.root(ASTRO_W)[:16]}", 0, web.root(ASTRO_W)))
        coffee_vid = init.add_vertex(surface.Vertex(f"web:{web.root(COFFEE_W)[:16]}", 0, web.root(COFFEE_W)))
        p0 = surface.Generator.propose_rewrite(init, astro_vid, ASTRO_W, ADAPTER_B, ASTRO_PNG)
        d1 = surface.Critic.verify(init, p0).next_dah
        p1 = surface.Generator.propose_compose(d1, astro_vid, [ASTRO_W], [LUMA_W], target=compose.luma_target(ASTRO_PNG))
        d2 = surface.Critic.verify(d1, p1).next_dah
        p2 = surface.Generator.propose_compose(d2, coffee_vid, [COFFEE_W, LUMA_W], [CURVE_W], target=compose.luma_target(COFFEE_PNG))
        luma_levels = deep.compose([ASTRO_W, LUMA_W])[-1]
        luma_vid = list(p1.delta.edges.values())[0].targets[0]
        p3 = surface.Generator.propose_interact(d2, luma_vid, luma_levels, np.array([192], np.uint8), BLEND_W)

        final_dah, verdicts = surface.play(init, [p0, p1, p2, p3])
        self.assertEqual(surface.record(final_dah, verdicts), text)

    def test_surface_tensor_map(self):
        for m in PINS["tensors"]["maps"]:
            if m["kind"] == "surface":
                b = tensor.of_file("surface", path(m["of"]))
                self.assertEqual((tensor.root(b), len(b)), (m["root"], m["bytes"]))
                refuses(self, "kind_mismatch", tensor.inverse, b)

    def test_surface1_parse_refusals(self):
        text = path(SURF["records"][0]["path"]).read_text("ascii")
        refuses(self, "bad_surface", surface.parse, text.replace("\n", "\r\n"))
        refuses(self, "bad_surface", surface.parse, text[:-1])
        # Corrupt %dah root -> bad_head
        bad_dah = text[:-1].rsplit("\n", 1)[0] + f"\n%dah {'00' * 32} max_rank=2\n"
        refuses(self, "bad_head", surface.parse, bad_dah)
        # Admitted round with ox=none -> bad_surface
        bad_ox = text.replace("verdict=admitted ox=", "verdict=admitted ox=none #", 1)
        refuses(self, "bad_surface", surface.parse, bad_ox)
        # Admitted round with wrong O(x) binary version -> bad_surface (both parse and tensor.of_surface)
        bad_ver = text.replace("verdict=admitted ox=00000002", "verdict=admitted ox=00000001", 1)
        refuses(self, "bad_surface", surface.parse, bad_ver)
        refuses(self, "bad_surface", tensor.of_surface, bad_ver)
        # record() refuses vertex ids or edge labels that violate surface1 grammar
        bad_v_dah = surface.Dah()
        bad_v_dah.add_vertex(surface.Vertex("bad id with spaces", 0, "00" * 32))
        refuses(self, "bad_surface", surface.record, bad_v_dah, [])
        bad_e_dah = surface.Dah()
        va = bad_e_dah.add_vertex(surface.Vertex("a", 0, "00" * 32))
        vb = bad_e_dah.add_vertex(surface.Vertex("b", 1, "11" * 32))
        bad_e_dah.add_edge(surface.Hyperedge("BAD_LABEL", (va,), (vb,), "22" * 32))
        refuses(self, "bad_surface", surface.record, bad_e_dah, [])

    def test_cli(self):
        p = str(path(SURF["records"][0]["path"]))
        self.assertEqual(surface.main(["head", p]), 0)
        self.assertEqual(surface.main(["check", p]), 0)


if __name__ == "__main__":
    unittest.main()
