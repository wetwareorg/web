"""Issue #33: recurrent world1 rollout records on git/1 edges + kline1 trajectory-gain critic + http428 QUERY."""

import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
import compose  # noqa: E402
import git1  # noqa: E402
import http_channel  # noqa: E402
import surface  # noqa: E402
import tensor  # noqa: E402
import web  # noqa: E402
import world  # noqa: E402


def _make_recurrent_kernel(grid=(4, 4), d_s=2, d_a=1, gain=0.25):
    """Exact Q30 web2 relu1 transition kernel:
    gather offsets ((0,0), (0,-1)) -> 2*d_s=4 + d_a=1 + seed=1 -> d_in=6.
    """
    d_in = 2 * d_s + d_a + 1
    h = 4
    W1 = np.zeros((d_in, h), dtype=np.float32)
    b1 = np.zeros(h, dtype=np.float32)
    # Channel 0 blends center + left neighbor + action + tiny seed nudge
    W1[0, 0] = 0.25
    W1[2, 0] = gain
    W1[4, 0] = 0.125
    W1[5, 0] = 0.03125
    b1[0] = 0.5
    # Channel 1 preserves center ch1
    W1[1, 1] = 0.5
    b1[1] = 0.5

    W_out = np.zeros((h, d_s), dtype=np.float32)
    b_out = np.full(d_s, -1.0, dtype=np.float32)
    W_out[0, 0] = 2.0
    W_out[1, 1] = 2.0
    return web.pack_web2(grid, d_in, d_s, h, 1, [W1, b1, W_out, b_out], activation=web.ACT_RELU1, layers=1)


class TestWorld1RolloutAndCritic(unittest.TestCase):
    def setUp(self):
        self.grid = (4, 4)
        self.gather = surface.GatherSpec(offsets=((0, 0), (0, -1)), padding="wrap")
        self.kernel = _make_recurrent_kernel(grid=self.grid, d_s=2, d_a=1)
        z0 = np.zeros(self.grid + (2,), dtype=np.int64)
        z0[1, 1, 0] = 1 << (web.EXACT_Q - 1)
        z0[:, :, 1] = -(1 << (web.EXACT_Q - 2))
        self.z0_blob = tensor.of_world_state(z0, step=0, q_scale=web.EXACT_Q)

    def test_horizon_gt_64_exact_replay_and_counterfactual_git1_prefix_sharing(self):
        """Horizon T=70 (> deep1.MAX_STAGES=64) replays bit-for-bit; counterfactual branches share git/1 prefix."""
        horizon = 70
        actions = [np.array([200 if i % 2 == 0 else 60], dtype=np.uint8) for i in range(horizon)]
        seeds = [1000 + i for i in range(horizon)]

        r1 = world.rollout(self.z0_blob, self.kernel, self.gather, actions, seeds, channel_indices=(0,))
        self.assertEqual(len(r1.steps), horizon)
        self.assertEqual(len(r1.states), horizon + 1)

        replayed = world.verify_rollout(
            self.z0_blob,
            self.kernel,
            self.gather,
            actions,
            seeds,
            r1.steps,
            claimed_graph_root=r1.graph_root,
            channel_indices=(0,),
        )
        self.assertEqual(replayed.graph_root, r1.graph_root)

        # Counterfactual branch: identical 5-step prefix, diverges on steps 6..10
        prefix_actions = actions[:5]
        prefix_seeds = seeds[:5]
        branch_a = world.rollout(
            self.z0_blob,
            self.kernel,
            self.gather,
            prefix_actions + [np.array([240], dtype=np.uint8)] * 5,
            prefix_seeds + [2001, 2002, 2003, 2004, 2005],
            channel_indices=(0,),
        )
        branch_b = world.rollout(
            self.z0_blob,
            self.kernel,
            self.gather,
            prefix_actions + [np.array([20], dtype=np.uint8)] * 5,
            prefix_seeds + [3001, 3002, 3003, 3004, 3005],
            channel_indices=(0,),
        )
        # Shared prefix has identical edge IDs
        self.assertEqual([s.edge_eid for s in branch_a.steps[:5]], [s.edge_eid for s in branch_b.steps[:5]])
        self.assertNotEqual(branch_a.steps[5].edge_eid, branch_b.steps[5].edge_eid)

        union_graph = world.branch_union(branch_a, branch_b)
        # 5 shared prefix edges + 5 unique edges from A + 5 unique edges from B = 15 (not 20!)
        self.assertEqual(len(union_graph.edges), 15)
        self.assertEqual(len(git1.root(union_graph)), 32)

    def test_tampered_roots_and_seed_mismatch_refused(self):
        actions = [np.array([180], dtype=np.uint8)] * 4
        seeds = [11, 22, 33, 44]
        rec = world.rollout(self.z0_blob, self.kernel, self.gather, actions, seeds, channel_indices=(0,))

        # Tamper intermediate z_t root
        tampered = list(rec.steps)
        tampered[1] = replace(tampered[1], next_z_root="0" * 64)
        with self.assertRaises(web.Refusal) as ctx:
            world.verify_rollout(self.z0_blob, self.kernel, self.gather, actions, seeds, tampered, channel_indices=(0,))
        self.assertEqual(ctx.exception.code, "root_mismatch")

        # Seed mismatch
        bad_seed_steps = list(rec.steps)
        bad_seed_steps[2] = replace(bad_seed_steps[2], seed=999)
        with self.assertRaises(web.Refusal) as ctx:
            world.verify_rollout(self.z0_blob, self.kernel, self.gather, actions, seeds, bad_seed_steps, channel_indices=(0,))
        self.assertEqual(ctx.exception.code, "bad_seed")

        # Tampered graph root
        with self.assertRaises(web.Refusal) as ctx:
            world.verify_rollout(
                self.z0_blob,
                self.kernel,
                self.gather,
                actions,
                seeds,
                rec.steps,
                claimed_graph_root="f" * 64,
                channel_indices=(0,),
            )
        self.assertEqual(ctx.exception.code, "root_mismatch")

    def test_pinned_trajectory_gain_critic_recall_and_refusals(self):
        # Two independent real trajectories (each 3 frames of 4x4 uint8 observations)
        real_1 = [np.full((4, 4, 1), 100 + 10 * t, dtype=np.uint8) for t in range(3)]
        real_2 = [np.full((4, 4, 1), 50 + 20 * t, dtype=np.uint8) for t in range(3)]

        # Baseline predictions (off by 20)
        base_1 = [np.full((4, 4, 1), 80 + 10 * t, dtype=np.uint8) for t in range(3)]
        base_2 = [np.full((4, 4, 1), 30 + 20 * t, dtype=np.uint8) for t in range(3)]

        # Good candidate improves on BOTH independent trajectories (off by 5)
        good_1 = [np.full((4, 4, 1), 95 + 10 * t, dtype=np.uint8) for t in range(3)]
        good_2 = [np.full((4, 4, 1), 45 + 20 * t, dtype=np.uint8) for t in range(3)]

        cid = compose.world_critic_id("traj-inv-mae-2dp")
        res = compose.trajectory_recall([base_1, base_2], [good_1, good_2], [real_1, real_2], critic=cid)
        self.assertTrue(res["recalled"])
        self.assertEqual(res["recall"], compose.RECALL)
        self.assertEqual(res["critic"], cid)

        # Degrading on the second trajectory is refused with not_kline (K2/K10)
        bad_2 = [np.full((4, 4, 1), 10 + 20 * t, dtype=np.uint8) for t in range(3)]
        with self.assertRaises(web.Refusal) as ctx:
            compose.trajectory_recall([base_1, base_2], [good_1, bad_2], [real_1, real_2], critic=cid)
        self.assertEqual(ctx.exception.code, "not_kline")

        # Duplicate trajectory (only 1 independent trajectory) is refused with not_kline (RECALL = 2)
        with self.assertRaises(web.Refusal) as ctx:
            compose.trajectory_recall([base_1, base_1], [good_1, good_1], [real_1, real_1], critic=cid)
        self.assertEqual(ctx.exception.code, "not_kline")

        # Unknown critic ID is refused with unknown_critic (K1/K10)
        with self.assertRaises(web.Refusal) as ctx:
            compose.trajectory_recall([base_1, base_2], [good_1, good_2], [real_1, real_2], critic="0" * 64)
        self.assertEqual(ctx.exception.code, "unknown_critic")

        # Mismatched baseline horizon/shape must be refused rather than counted as a gain
        with self.assertRaises(web.Refusal) as ctx:
            compose.trajectory_recall([base_1[:1], base_2], [good_1, good_2], [real_1, real_2], critic=cid)
        self.assertEqual(ctx.exception.code, "shape_mismatch")

    def test_http428_query_falsification_probe(self):
        actions = [np.array([150], dtype=np.uint8)] * 3
        seeds = [7, 8, 9]
        rec = world.rollout(self.z0_blob, self.kernel, self.gather, actions, seeds, channel_indices=(0,))
        body = json.dumps(
            {
                "graph_root": rec.graph_root,
                "steps": [
                    {
                        "action_root": s.action_root,
                        "edge_eid": s.edge_eid,
                        "next_z_root": s.next_z_root,
                        "obs_view_root": s.obs_view_root,
                        "prev_z_root": s.prev_z_root,
                        "seed": s.seed,
                        "step": s.step,
                    }
                    for s in rec.steps
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

        def verify_fn(raw: bytes) -> dict:
            data = json.loads(raw.decode("utf-8"))
            claimed = [world.WorldStep(**item) for item in data["steps"]]
            verified = world.verify_rollout(
                self.z0_blob,
                self.kernel,
                self.gather,
                actions,
                seeds,
                claimed,
                claimed_graph_root=data["graph_root"],
                channel_indices=(0,),
            )
            return {"graph_root": verified.graph_root, "steps": len(verified.steps)}

        headers = {"Repr-Digest": http_channel.format_repr_digest(body)}
        status, resp_headers, reply = http_channel.query_world_rollout(body, headers, verify_fn=verify_fn)
        self.assertEqual(status, 200)
        parsed = json.loads(reply.decode("utf-8"))
        self.assertTrue(parsed["admitted"])
        self.assertEqual(parsed["verdict"]["graph_root"], rec.graph_root)
        self.assertIn("Repr-Digest", resp_headers)

        # Wire signatures / Authorization headers are forbidden (HOTL)
        sig_headers = {**headers, "Signature": "fake-sig"}
        status_sig, _, reply_sig = http_channel.query_world_rollout(body, sig_headers, verify_fn=verify_fn)
        self.assertEqual(status_sig, 400)
        self.assertEqual(json.loads(reply_sig.decode("utf-8"))["refused"], "bad_digest")


if __name__ == "__main__":
    unittest.main()
