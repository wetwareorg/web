"""Issue #32: exact world-context state z_t in tmap1 + lossy declared observation views (K3)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
import http_channel  # noqa: E402
import project  # noqa: E402
import tensor  # noqa: E402
import web  # noqa: E402


class TestWorldStateTmap1(unittest.TestCase):
    def test_canonical_roundtrip_and_root(self):
        z = (np.arange(4 * 4 * 3, dtype=np.int64).reshape(4, 4, 3) - 24) * (1 << 24)
        blob = tensor.of_world_state(z, step=7, q_scale=web.EXACT_Q)
        k, raw = tensor.unpack(blob)
        self.assertEqual(k, tensor.WORLD_STATE_KIND)
        self.assertEqual(tensor.pack(k, raw), blob)

        ws = tensor.to_world_state(blob)
        self.assertEqual(ws["step"], 7)
        self.assertEqual(ws["q_scale"], web.EXACT_Q)
        self.assertEqual(ws["root"], tensor.root(blob))
        self.assertTrue(np.array_equal(ws["z"], z))

    def test_refuses_non_finite_bad_dtype_rank_and_lossy_feedback(self):
        # NaN / Inf / -0.0
        for bad_val in (np.nan, np.inf, -np.inf, -0.0):
            arr = np.array([[bad_val, 1.0], [2.0, 3.0]], dtype=np.float32)
            with self.assertRaises(web.Refusal) as ctx:
                tensor.of_world_state(arr, q_scale=0)
            self.assertEqual(ctx.exception.code, "bad_map")

        # uint8 bottleneck refused for authoritative z_t
        with self.assertRaises(web.Refusal) as ctx:
            tensor.of_world_state(np.zeros((4, 4), dtype=np.uint8), q_scale=0)
        self.assertEqual(ctx.exception.code, "bad_map")

        # Rank > 8 refused
        with self.assertRaises(web.Refusal) as ctx:
            tensor.of_world_state(np.zeros((1,) * 9, dtype=np.int64), q_scale=web.EXACT_Q)
        self.assertEqual(ctx.exception.code, "bad_map")

        # Feeding a lossy web1 blob back as authoritative z_t is refused (K3)
        tiny_web = web.encode(np.full((4, 4, 1), 128, dtype=np.uint8), hidden=4, steps=10)
        with self.assertRaises(web.Refusal) as ctx:
            tensor.to_world_state(tiny_web)
        self.assertEqual(ctx.exception.code, "bad_magic")

        # Feeding a tmap1 of kind "web" back as authoritative z_t is refused (K3)
        web_tmap = tensor.of_web(tiny_web)
        with self.assertRaises(web.Refusal) as ctx:
            tensor.to_world_state(web_tmap)
        self.assertEqual(ctx.exception.code, "kind_mismatch")

        with self.assertRaises(web.Refusal) as ctx:
            project.project_world_state(tiny_web, d=1)
        self.assertEqual(ctx.exception.code, "bad_magic")

    def test_declared_lossy_view_and_http_203(self):
        z = np.linspace(-1.0, 1.0, 4 * 4 * 3, dtype=np.float64).reshape(4, 4, 3)
        z_q30 = np.rint(z * (1 << web.EXACT_Q)).astype(np.int64)
        tmap_blob = tensor.of_world_state(z_q30, step=1, q_scale=web.EXACT_Q)

        view_a = project.project_world_state(tmap_blob, d=3, bounds="-1,1")
        view_b = project.project_world_state(tmap_blob, d=3, bounds="-1,1")
        self.assertFalse(view_a["exact"])
        self.assertEqual(view_a["source_root"], tensor.root(tmap_blob))
        self.assertEqual(view_a["levels_root"], view_b["levels_root"])
        self.assertTrue(np.array_equal(view_a["grid"], view_b["grid"]))

        web_blob = project.encode(view_a["grid"], hidden=8, steps=20)
        status, headers, body = http_channel.serve_world_state_view(
            tmap_blob,
            web_blob,
            f"https://example.org/tmap/{view_a['source_root']}",
            view_id=view_a["view_id"],
        )
        self.assertEqual(status, 203)
        self.assertIn('rel="canonical"', headers["Link"])
        self.assertIn(http_channel.MEDIA_TMAP1, headers["Link"])
        self.assertEqual(body, web_blob)

    def test_zero_quantization_drift_vs_uint8_bottleneck(self):
        """Multi-step tiny increment (1/1024 per step over 32 steps) has zero drift in tmap1 Q30,
        whereas a uint8 handoff loses the sub-LSB increment at every step."""
        steps = 32
        delta_q30 = 1 << (web.EXACT_Q - 10)  # 1/1024, below 1/255 uint8 quantum
        z0 = np.zeros((4, 4, 1), dtype=np.int64)

        # Authoritative tmap1 Q30 rollout
        cur_blob = tensor.of_world_state(z0, step=0, q_scale=web.EXACT_Q)
        for s in range(1, steps + 1):
            ws = tensor.to_world_state(cur_blob)
            z_next = ws["z"] + delta_q30
            cur_blob = tensor.of_world_state(z_next, step=s, q_scale=web.EXACT_Q)
        final_q30 = tensor.to_world_state(cur_blob)["z"]
        expected_q30 = z0 + steps * delta_q30
        self.assertTrue(np.array_equal(final_q30, expected_q30))

        # Equivalent uint8 bottleneck baseline loses the sub-quantum update every step
        u8_state = np.full((4, 4, 1), 128, dtype=np.uint8)
        for _ in range(steps):
            # Convert uint8 -> float [-1, 1], add 1/1024, re-quantize to uint8
            f = (u8_state.astype(np.float64) / 127.5) - 1.0 + (1.0 / 1024.0)
            u8_state = web.to_levels(f)
        # Every single step rounds back to 128 -> total drift equals the entire true signal (32/1024)
        self.assertTrue(np.all(u8_state == 128))
        self.assertGreater(int(final_q30[0, 0, 0]), 0)


if __name__ == "__main__":
    unittest.main()
