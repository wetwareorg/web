"""Reference `world1`: recurrent rollout records on `git/1` edges with exact Q30 replay (#33).

Combines `web2`/`surface1` local-gather transition kernels (#31) and `tmap1` exact `world-state` z_t +
declared lossy observation views (#32) into recurrent `git/1` rollout graphs without `deep1`'s 64-stage cap.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import git1  # noqa: E402
import project  # noqa: E402
import surface  # noqa: E402
import tensor  # noqa: E402
import web  # noqa: E402

MAX_SEED = (1 << 63) - 1
STEP_LABEL = "world1/step"


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed <= MAX_SEED):
        raise web.Refusal("bad_seed", f"seed must be u63 (0..2^63-1), got {seed!r}")
    return seed


def seed_to_q30(seed: int, grid: tuple[int, ...]) -> np.ndarray:
    """Deterministic integer-only Q30 seed channel broadcast across `grid` (|x| <= 2^29)."""
    s = _check_seed(seed)
    digest = hashlib.sha256(b"world1-seed/1" + s.to_bytes(8, "big")).digest()
    raw = int.from_bytes(digest[:8], "big")
    # Map uniformly into [-2^29, 2^29 - 1]
    val = (raw & ((1 << 30) - 1)) - (1 << 29)
    return np.full(grid + (1,), val, dtype=np.int64)


def _action_root(action: np.ndarray) -> str:
    arr = np.asarray(action)
    arr = arr.astype(arr.dtype.newbyteorder("<"), order="C")
    h = hashlib.sha256(b"world1-action/1")
    h.update(arr.dtype.str.encode("ascii"))
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class WorldStep:
    step: int
    seed: int
    action_root: str
    prev_z_root: str
    next_z_root: str
    obs_view_root: str
    edge_eid: str


@dataclass(frozen=True)
class WorldRollout:
    z0_root: str
    kernel_root: str
    gather_root: str
    steps: tuple[WorldStep, ...]
    states: tuple[bytes, ...]
    obs_views: tuple[dict, ...]
    graph: git1.Graph
    graph_root: str


def rollout_step(
    z_tmap_blob: bytes,
    action: np.ndarray,
    seed: int,
    kernel_blob: bytes,
    gather: surface.GatherSpec,
    *,
    action_is_q30: bool = False,
    view_d: int = 1,
    view_bounds: str = "-1,1",
    channel_indices: Sequence[int] | None = None,
) -> tuple[bytes, dict, WorldStep, git1.Graph]:
    """Execute one deterministic Q30 recurrent world-model step `z_{t+1} = F(z_t, a_t, seed_t)`."""
    s = _check_seed(seed)
    ws = tensor.to_world_state(z_tmap_blob)
    if ws["q_scale"] != web.EXACT_Q or ws["z"].dtype != np.dtype("<i8"):
        raise web.Refusal("bad_map", "world1 requires Q30 <i8 world-state tmap1")
    z_t = ws["z"]
    step_t = ws["step"]
    grid = z_t.shape[:-1]
    w2 = web.unpack_web2(kernel_blob)
    kernel_root = web.root(kernel_blob)

    act_arr = np.asarray(action, dtype=np.int64 if action_is_q30 else np.uint8)
    seed_chan = seed_to_q30(s, grid)
    x = surface.gather_features(
        z_t,
        act_arr,
        gather,
        context_levels=seed_chan,
        state_is_q30=True,
        action_is_q30=action_is_q30,
        context_is_q30=True,
    )
    if x.shape[1] != w2["d_in"]:
        raise web.Refusal("bad_stage", f"web2 kernel d_in={w2['d_in']}, gathered features have {x.shape[1]}")

    out_q30 = np.empty((len(x), w2["d_out"]), dtype=np.int64)
    for i in range(0, len(x), web.DECODE_ROWS):
        out_q30[i : i + web.DECODE_ROWS] = web.exact_forward_web2_q30(x[i : i + web.DECODE_ROWS], w2)
    q_max = 1 << web.EXACT_Q
    z_next = np.clip(out_q30, -q_max, q_max).reshape(*grid, w2["d_out"])
    next_step = step_t + 1
    z_next_blob = tensor.of_world_state(z_next, step=next_step, q_scale=web.EXACT_Q)
    next_z_root = tensor.root(z_next_blob)

    obs_view = project.project_world_state(
        z_next_blob,
        d=view_d,
        bounds=view_bounds,
        channel_indices=channel_indices,
    )
    obs_view_root = obs_view["levels_root"]
    a_root = _action_root(act_arr)

    v_prev = git1.Vertex(id=f"z:{ws['root'][:24]}", rank=step_t, payload=bytes.fromhex(ws["root"]))
    v_kern = git1.Vertex(id=f"kernel:{kernel_root[:24]}", rank=0, payload=bytes.fromhex(kernel_root))
    v_next = git1.Vertex(id=f"z:{next_z_root[:24]}", rank=next_step, payload=bytes.fromhex(next_z_root))

    proof = hashlib.sha256(
        b"world1-step/1"
        + next_step.to_bytes(8, "big")
        + s.to_bytes(8, "big")
        + bytes.fromhex(gather.root())
        + bytes.fromhex(a_root)
        + bytes.fromhex(ws["root"])
        + bytes.fromhex(next_z_root)
        + bytes.fromhex(obs_view_root)
    ).digest()

    src_refs = tuple(
        sorted(
            (git1.Ref(v_prev.vid(), v_prev.rank), git1.Ref(v_kern.vid(), v_kern.rank)),
            key=lambda r: r.vid,
        )
    )
    tgt_refs = (git1.Ref(v_next.vid(), v_next.rank),)
    edge = git1.Edge(label=STEP_LABEL, src=src_refs, tgt=tgt_refs, proof=proof)
    step_graph = git1.Graph(vertices=(v_prev, v_kern, v_next), edges=(edge,))
    # Canonicalize via join with empty graph
    step_graph = git1.join(step_graph, git1.Graph())

    step_rec = WorldStep(
        step=next_step,
        seed=s,
        action_root=a_root,
        prev_z_root=ws["root"],
        next_z_root=next_z_root,
        obs_view_root=obs_view_root,
        edge_eid=edge.eid().hex(),
    )
    return z_next_blob, obs_view, step_rec, step_graph


def rollout(
    z0_tmap_blob: bytes,
    kernel_blob: bytes,
    gather: surface.GatherSpec,
    actions: Sequence[np.ndarray],
    seeds: Sequence[int],
    *,
    action_is_q30: bool = False,
    view_d: int = 1,
    view_bounds: str = "-1,1",
    channel_indices: Sequence[int] | None = None,
) -> WorldRollout:
    """Run an arbitrary-horizon recurrent rollout (supports horizon > 64) on canonical `git/1` edges."""
    if not actions or len(actions) != len(seeds):
        raise web.Refusal("bad_rollout", "actions and seeds must be non-empty and equal length")
    ws0 = tensor.to_world_state(z0_tmap_blob)
    kernel_root = web.root(kernel_blob)
    gather_root = gather.root()

    cur_blob = z0_tmap_blob
    states = [z0_tmap_blob]
    steps: list[WorldStep] = []
    obs_views: list[dict] = []
    vertices: list[git1.Vertex] = []
    edges: list[git1.Edge] = []

    for act, seed in zip(actions, seeds):
        cur_blob, obs_view, step_rec, step_graph = rollout_step(
            cur_blob,
            act,
            seed,
            kernel_blob,
            gather,
            action_is_q30=action_is_q30,
            view_d=view_d,
            view_bounds=view_bounds,
            channel_indices=channel_indices,
        )
        states.append(cur_blob)
        steps.append(step_rec)
        obs_views.append(obs_view)
        vertices.extend(step_graph.vertices)
        edges.extend(step_graph.edges)

    graph = git1.join(git1.Graph(tuple(vertices), tuple(edges)), git1.Graph())

    return WorldRollout(
        z0_root=ws0["root"],
        kernel_root=kernel_root,
        gather_root=gather_root,
        steps=tuple(steps),
        states=tuple(states),
        obs_views=tuple(obs_views),
        graph=graph,
        graph_root=git1.root(graph).hex(),
    )


def branch_union(left: WorldRollout, right: WorldRollout) -> git1.Graph:
    """Counterfactual branch union via `git/1` join: shared prefix vertices & edges are never duplicated."""
    return git1.join(left.graph, right.graph)


def verify_rollout(
    z0_tmap_blob: bytes,
    kernel_blob: bytes,
    gather: surface.GatherSpec,
    actions: Sequence[np.ndarray],
    seeds: Sequence[int],
    claimed_steps: Sequence[WorldStep],
    *,
    claimed_graph_root: str | None = None,
    action_is_q30: bool = False,
    view_d: int = 1,
    view_bounds: str = "-1,1",
    channel_indices: Sequence[int] | None = None,
) -> WorldRollout:
    """Deterministically replay and verify a claimed `world1` rollout (`P == NP`, K1/K5)."""
    if len(claimed_steps) != len(actions) or len(claimed_steps) != len(seeds):
        raise web.Refusal("bad_rollout", "claimed_steps length does not match actions/seeds")
    for idx, (claimed, expected_seed) in enumerate(zip(claimed_steps, seeds)):
        _check_seed(expected_seed)
        if claimed.seed != expected_seed:
            raise web.Refusal("bad_seed", f"step {idx + 1}: seed mismatch ({claimed.seed} != {expected_seed})")

    replayed = rollout(
        z0_tmap_blob,
        kernel_blob,
        gather,
        actions,
        seeds,
        action_is_q30=action_is_q30,
        view_d=view_d,
        view_bounds=view_bounds,
        channel_indices=channel_indices,
    )
    for claimed, actual in zip(claimed_steps, replayed.steps):
        if (
            claimed.step != actual.step
            or claimed.action_root != actual.action_root
            or claimed.prev_z_root != actual.prev_z_root
            or claimed.next_z_root != actual.next_z_root
            or claimed.obs_view_root != actual.obs_view_root
            or claimed.edge_eid != actual.edge_eid
        ):
            raise web.Refusal("root_mismatch", f"step {actual.step}: claimed record disagrees with exact Q30 replay")

    if claimed_graph_root is not None and claimed_graph_root != replayed.graph_root:
        raise web.Refusal("root_mismatch", f"graph root {claimed_graph_root} != replayed {replayed.graph_root}")
    return replayed
