"""Issue #31: web2 decoupled d_in + surface1 deterministic local neighborhood gather."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
import deep  # noqa: E402
import surface  # noqa: E402
import web  # noqa: E402


def _make_advection_occlusion_kernel(grid=(8, 8), d_s=4, d_a=2):
    """Exact Q30 web2 relu1 kernel with d_in > 3:
    - Stencil: ((0, 0), (0, -1)) -> center cell + left neighbor (2 * d_s = 8 channels)
    - Coords: 2 channels
    - Action: d_a = 2 channels (move_right, ...)
    Total d_in = 8 + 2 + 2 = 12 >> r = 2.
    Advects channel 0 from left neighbor (idx 4) unless occluded by center channel 3 (idx 3).
    """
    d_in = 2 * d_s + 2 + d_a
    h = 4
    d_out = d_s
    # relu1 maps [0, 1] -> [0, 1]; shift Q30 inputs [-1, 1] to [0, 1] via 0.5*x + 0.5
    W1 = np.zeros((d_in, h), dtype=np.float32)
    b1 = np.zeros(h, dtype=np.float32)
    # Unit 0: left neighbor ch0 (idx 4) attenuated by center occluder ch3 (idx 3) and gated by action[0] (idx 10)
    W1[4, 0] = 0.5
    W1[3, 0] = -0.5
    W1[10, 0] = 0.25
    b1[0] = 0.25
    # Unit 1: preserve center ch1 (idx 1)
    W1[1, 1] = 0.5
    b1[1] = 0.5
    # Unit 2: preserve center ch2 (idx 2)
    W1[2, 2] = 0.5
    b1[2] = 0.5
    # Unit 3: preserve center occluder ch3 (idx 3)
    W1[3, 3] = 0.5
    b1[3] = 0.5

    W_out = np.zeros((h, d_out), dtype=np.float32)
    b_out = np.full(d_out, -1.0, dtype=np.float32)
    for c in range(d_out):
        W_out[c, c] = 2.0

    return web.pack_web2(
        grid,
        d_in,
        d_out,
        h,
        1,
        [W1, b1, W_out, b_out],
        activation=web.ACT_RELU1,
        layers=1,
    )


class TestSurfaceGatherWeb2(unittest.TestCase):
    def test_multichannel_motion_and_occlusion_exact_replay(self):
        """d_s=4, d_a=2 (d_s + d_a = 6 > 3) spatial advection + occlusion with bit-for-bit replay."""
        grid = (8, 8)
        state = np.zeros(grid + (4,), dtype=np.uint8)
        # Moving object at (3, 2) in channel 0
        state[3, 2, 0] = 255
        # Static occluder wall at (3, 4) in channel 3
        state[3, 4, 3] = 255
        # Background markers in ch1/ch2
        state[:, :, 1] = 128
        state[:, :, 2] = 64

        action = np.array([255, 0], dtype=np.uint8)  # move right
        gather = surface.GatherSpec(
            offsets=((0, 0), (0, -1)),
            padding="zero",
            include_coords=True,
        )
        kernel = _make_advection_occlusion_kernel(grid=grid, d_s=4, d_a=2)
        w2 = web.unpack_web2(kernel)
        self.assertEqual(w2["d_in"], 12)
        self.assertEqual(w2["grid"], grid)

        step1_a = surface.interact(state, action, kernel, gather=gather)
        step1_b = surface.interact(state, action, kernel, gather=gather)
        self.assertEqual(step1_a.shape, grid + (4,))
        self.assertTrue(np.array_equal(step1_a, step1_b))

        # Object advected from (3, 2) -> (3, 3)
        self.assertGreater(int(step1_a[3, 3, 0]), int(step1_a[3, 2, 0]))
        # Occluder at (3, 4) suppresses channel 0 even after a second advection step
        step2 = surface.interact(step1_a, action, kernel, gather=gather)
        self.assertLess(int(step2[3, 4, 0]), int(step1_a[3, 3, 0]))

    def test_padding_modes_zero_clamp_wrap(self):
        state = np.arange(16, dtype=np.uint8).reshape(4, 4, 1) * 16
        for mode in ("zero", "clamp", "wrap"):
            g = surface.GatherSpec(offsets=((0, -1),), padding=mode)
            feats = surface.gather_features(state, None, g)
            self.assertEqual(feats.shape, (16, 1))
            if mode == "zero":
                self.assertEqual(int(feats[0, 0]), 0)
            elif mode == "clamp":
                self.assertEqual(int(feats[0, 0]), int(deep.AXIS[state[0, 0, 0]]))
            elif mode == "wrap":
                self.assertEqual(int(feats[0, 0]), int(deep.AXIS[state[0, 3, 0]]))

    def test_pointwise_backward_compatibility(self):
        stage = surface.blend_stage(alpha=0.5)
        state = np.full((4, 4, 1), 40, dtype=np.uint8)
        action = np.full((4, 4, 1), 200, dtype=np.uint8)
        out = surface.interact(state, action, stage)
        self.assertEqual(out.shape, (4, 4, 1))
        self.assertTrue(np.all(np.abs(out.astype(np.int32) - 120) <= 2))

    def test_closed_list_refusals(self):
        # Empty offsets
        with self.assertRaises(web.Refusal) as ctx:
            surface.GatherSpec(offsets=())
        self.assertEqual(ctx.exception.code, "bad_gather")

        # Duplicate offsets
        with self.assertRaises(web.Refusal) as ctx:
            surface.GatherSpec(offsets=((0, 0), (0, 0)))
        self.assertEqual(ctx.exception.code, "bad_gather")

        # Invalid padding mode
        with self.assertRaises(web.Refusal) as ctx:
            surface.GatherSpec(offsets=((0, 0),), padding="reflect")
        self.assertEqual(ctx.exception.code, "bad_gather")

        # Out-of-bounds offset radius
        with self.assertRaises(web.Refusal) as ctx:
            surface.GatherSpec(offsets=((99, 0),))
        self.assertEqual(ctx.exception.code, "bad_gather")

        # Stencil rank mismatch vs state grid
        state = np.zeros((4, 4, 2), dtype=np.uint8)
        with self.assertRaises(web.Refusal) as ctx:
            surface.gather_features(state, None, surface.GatherSpec(offsets=((0,),)))
        self.assertEqual(ctx.exception.code, "bad_gather")

        # Channel count mismatch vs web2 kernel d_in
        kernel = _make_advection_occlusion_kernel(grid=(4, 4), d_s=4, d_a=2)
        with self.assertRaises(web.Refusal) as ctx:
            surface.interact(state, None, kernel, gather=surface.GatherSpec(offsets=((0, 0),)))
        self.assertEqual(ctx.exception.code, "bad_stage")

        # web2 header validation: relu1 with omega0 != 1
        with self.assertRaises(web.Refusal) as ctx:
            web.pack_web2((4, 4), 4, 2, 4, 30, [], activation=web.ACT_RELU1, layers=1)
        self.assertEqual(ctx.exception.code, "bad_header")

        # Q30 range check must reject INT64_MIN (-2^63), whose abs() overflows int64
        int64_min_state = np.full((4, 4, 1), -(1 << 63), dtype=np.int64)
        with self.assertRaises(web.Refusal) as ctx:
            surface.gather_features(int64_min_state, None, surface.GatherSpec(offsets=((0, 0),)), state_is_q30=True)
        self.assertEqual(ctx.exception.code, "bad_gather")
        w2 = web.unpack_web2(kernel)
        with self.assertRaises(web.Refusal) as ctx:
            web.exact_forward_web2_q30(np.full((1, w2["d_in"]), -(1 << 63), dtype=np.int64), w2)
        self.assertEqual(ctx.exception.code, "bad_weight")


if __name__ == "__main__":
    unittest.main()
