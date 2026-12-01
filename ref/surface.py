"""Reference `surface1`: UAT interaction surfaces on `join-semilattice::DAH` (`%og-dah/1`), with a Gödel-machine
Generator vs deterministic von Neumann Critic loop (contract §18; WET-139 / WET-162).

Needs only Python 3.10+, numpy and sibling `ref/` modules (`web`, `deep`, `compose`, `tune`, `tensor`).
Promotes the ledger of shallow UAT networks (`.web`) into an arbitrary interaction surface:
- State is a `join-semilattice::DAH` (`%og-dah/1`, byte-identical to `wetwareorg/catalog/systems/dah-2.md` and
  `wetwareorg/helix/critic/core`): content-addressed vertices and directed hyperedges with strict rank monotonicity
  so concurrent transitions merge via associative, commutative, idempotent join (`⊔`) without cycles.
- Arbitrary interactions evaluate shallow UAT networks over `(state, action)` inputs in Q30 integers (`exact_forward`).
- The untrusted Gödel-machine `Generator` proposes transitions (`compose`, `interact`, `rewrite`) with private `O_top`
  witnesses; the deterministic von Neumann `Critic` replays the witness, enforces DAH invariants and utility gain,
  and emits only the 112-byte Observer World commitment `O(x)` ready for `helix/critic/guest` and `Bases.anchorDah`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compose  # noqa: E402
import deep  # noqa: E402
import tensor  # noqa: E402
import tune  # noqa: E402
import web  # noqa: E402

DAH_VERSION = 2
OX_LEN = 112
OBSERVER_ROOT = 1
OBSERVER_FRONTIER = 2
OBSERVER_LOCUS = 3
ZERO32 = "00" * 32

HEX32 = re.compile(r"[0-9a-f]{64}")
HEX112 = re.compile(r"[0-9a-f]{224}")
ID_RE = re.compile(r"[A-Za-z0-9_.:/-]{1,128}")
LABEL_RE = re.compile(r"[a-z][a-z0-9_-]{0,31}")
CODE_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")
KINDS = ("compose", "interact", "rewrite")

HEADER_RE = re.compile(r"%surface1 version=2 vertices=(0|[1-9][0-9]*) edges=(0|[1-9][0-9]*) rounds=(0|[1-9][0-9]*)")
VERTEX_RE = re.compile(r"%vertex ([A-Za-z0-9_.:/-]{1,128}) rank=(0|[1-9][0-9]*) payload=([0-9a-f]{64}) vid=([0-9a-f]{64})")
EDGE_RE = re.compile(
    r"%edge ([a-z][a-z0-9_-]{0,31}) sources=([0-9a-f]{64}(?:,[0-9a-f]{64})*) "
    r"targets=([0-9a-f]{64}(?:,[0-9a-f]{64})*) proof=([0-9a-f]{64}) eid=([0-9a-f]{64})"
)
ROUND_RE = re.compile(
    r"%round (0|[1-9][0-9]*) kind=(compose|interact|rewrite) "
    r"verdict=(admitted|refused:[a-z][a-z0-9_]{0,31}) ox=(none|[0-9a-f]{224})"
)
DAH_RE = re.compile(r"%dah ([0-9a-f]{64}) max_rank=(0|[1-9][0-9]*)")

Refusal = web.Refusal


# --- %og-dah/1 binary codec (byte-identical to catalog/systems/dah-2.md & helix/critic/core) ----------


def _lp(b: bytes) -> bytes:
    return struct.pack(">I", len(b)) + b


def _lp_list32(xs: list[bytes]) -> bytes:
    return struct.pack(">I", len(xs)) + b"".join(xs)


def _check_hex32(h: str, what: str = "hash") -> bytes:
    if not isinstance(h, str) or not HEX32.fullmatch(h):
        raise Refusal("bad_surface", f"invalid {what}: {h!r}")
    return bytes.fromhex(h)


def vid(id_str: str, rank: int, payload_hash: str) -> str:
    """Vertex id: SHA256('og-dah-v/1\\0' || lp(utf8(id)) || u64_be(rank) || payload_hash)."""
    if not isinstance(id_str, str) or not id_str:
        raise Refusal("bad_surface", "empty vertex id")
    if not isinstance(rank, int) or isinstance(rank, bool) or not 0 <= rank < (1 << 64):
        raise Refusal("bad_surface", f"bad rank: {rank!r}")
    ph = _check_hex32(payload_hash, "payload_hash")
    h = hashlib.sha256()
    h.update(b"og-dah-v/1\x00")
    h.update(_lp(id_str.encode("utf-8")))
    h.update(struct.pack(">Q", rank))
    h.update(ph)
    return h.hexdigest()


def eid(label: str, sources: list[str] | tuple[str, ...], targets: list[str] | tuple[str, ...], proof_hash: str) -> str:
    """Hyperedge id: SHA256('og-dah-e/1\\0' || lp(utf8(label)) || lp_list32(sources) || lp_list32(targets) || proof_hash)."""
    if not isinstance(label, str) or not label:
        raise Refusal("bad_surface", "empty edge label")
    src = [_check_hex32(s, "source") for s in sources]
    tgt = [_check_hex32(t, "target") for t in targets]
    pr = _check_hex32(proof_hash, "proof_hash")
    h = hashlib.sha256()
    h.update(b"og-dah-e/1\x00")
    h.update(_lp(label.encode("utf-8")))
    h.update(_lp_list32(src))
    h.update(_lp_list32(tgt))
    h.update(pr)
    return h.hexdigest()


def dah_root(vids: list[str] | set[str], eids: list[str] | set[str]) -> str:
    """Canonical DAH root: SHA256('og-dah-root/1\\0' || lp_list32(sorted unique vids) || lp_list32(sorted unique eids))."""
    sv = sorted({_check_hex32(v, "vid") for v in vids})
    se = sorted({_check_hex32(e, "eid") for e in eids})
    h = hashlib.sha256()
    h.update(b"og-dah-root/1\x00")
    h.update(_lp_list32(sv))
    h.update(_lp_list32(se))
    return h.hexdigest()


def _strictly_ascending(xs: list[str] | tuple[str, ...]) -> bool:
    raw = [_check_hex32(x, "vertex ref") for x in xs]
    return all(raw[i] < raw[i + 1] for i in range(len(raw) - 1))


@dataclass(frozen=True)
class Vertex:
    id: str
    rank: int
    payload_hash: str

    @property
    def vid(self) -> str:
        return vid(self.id, self.rank, self.payload_hash)

    def to_guest_dict(self) -> dict:
        return {"id": self.id, "rank": self.rank, "payload_hash": self.payload_hash}


@dataclass(frozen=True)
class Hyperedge:
    label: str
    sources: tuple[str, ...]
    targets: tuple[str, ...]
    proof_hash: str = ZERO32

    @property
    def eid(self) -> str:
        return eid(self.label, self.sources, self.targets, self.proof_hash)

    def to_guest_dict(self) -> dict:
        return {
            "label": self.label,
            "sources": list(self.sources),
            "targets": list(self.targets),
            "proof_hash": self.proof_hash,
        }


class Dah:
    """Content-addressed `join-semilattice::DAH` (`%og-dah/1`)."""

    def __init__(self) -> None:
        self.vertices: dict[str, Vertex] = {}
        self.edges: dict[str, Hyperedge] = {}

    def copy(self) -> Dah:
        out = Dah()
        out.vertices = dict(self.vertices)
        out.edges = dict(self.edges)
        return out

    def add_vertex(self, v: Vertex) -> str:
        key = v.vid
        self.vertices[key] = v
        return key

    def add_edge(self, e: Hyperedge) -> str:
        """Admit a hyperedge iff D1-D4 hold: non-empty strictly ascending known sources/targets, rank(s) < rank(t)."""
        if not e.sources:
            raise Refusal("empty_sources", "hyperedge has no sources")
        if not e.targets:
            raise Refusal("empty_targets", "hyperedge has no targets")
        if not _strictly_ascending(e.sources) or not _strictly_ascending(e.targets):
            raise Refusal("unsorted_or_dup", "sources and targets must be strictly ascending without duplicates")
        max_src = -1
        for s in e.sources:
            if s not in self.vertices:
                raise Refusal("unknown_vertex", f"unknown source {s}")
            max_src = max(max_src, self.vertices[s].rank)
        for t in e.targets:
            if t not in self.vertices:
                raise Refusal("unknown_vertex", f"unknown target {t}")
            if self.vertices[t].rank <= max_src:
                raise Refusal("rank_violation", f"target rank {self.vertices[t].rank} <= max source rank {max_src}")
        key = e.eid
        self.edges[key] = e
        return key

    def join(self, other: Dah) -> Dah:
        """Semilattice join (`⊔`): associative, commutative, idempotent union by content address."""
        out = self.copy()
        out.vertices.update(other.vertices)
        out.edges.update(other.edges)
        return out

    def max_rank(self) -> int:
        return max((v.rank for v in self.vertices.values()), default=0)

    def root(self) -> str:
        return dah_root(list(self.vertices.keys()), list(self.edges.keys()))

    def to_guest_dict(self) -> dict:
        return {
            "vertices": [self.vertices[k].to_guest_dict() for k in sorted(self.vertices)],
            "edges": [self.edges[k].to_guest_dict() for k in sorted(self.edges)],
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Dah):
            return False
        return set(self.vertices.keys()) == set(other.vertices.keys()) and set(self.edges.keys()) == set(other.edges.keys())


def ox(observer_tag: int, prev: Dah, delta: Dah) -> bytes:
    """112-byte Observer World public commitment `O(x)` matching `catalog/systems/dah-2.md` and `Bases.anchorDah`."""
    if not isinstance(observer_tag, int) or isinstance(observer_tag, bool) or not 0 <= observer_tag < (1 << 32):
        raise Refusal("bad_surface", f"bad observer_tag: {observer_tag!r}")
    nxt = prev.join(delta)
    out = (
        struct.pack(">II", DAH_VERSION, observer_tag)
        + bytes.fromhex(prev.root())
        + bytes.fromhex(delta.root())
        + bytes.fromhex(nxt.root())
        + struct.pack(">Q", nxt.max_rank())
    )
    assert len(out) == OX_LEN
    return out


def guest_witness(observer_tag: int, prev: Dah, delta: Dah) -> str:
    """JSON witness accepted directly by `wetwareorg/helix/critic/guest` stdin (`O_top`, local only)."""
    return json.dumps(
        {
            "observer_tag": observer_tag,
            "prev": prev.to_guest_dict(),
            "delta": delta.to_guest_dict(),
        },
        separators=(",", ":"),
        sort_keys=True,
    )


# --- Arbitrary UAT interaction surface evaluation (Q30 integer exact) --------------------------------


def interact(state_levels: np.ndarray, action_levels: np.ndarray | None, stage_blob: bytes) -> np.ndarray:
    """Evaluate one UAT interaction step: `stage_blob` reads `(state, action)` channels in Q30 integers.

    - `state_levels`: uint8 array of shape `grid + (d_s,)`.
    - `action_levels`: optional uint8 array of shape `grid + (d_a,)` or `(d_a,)` (broadcast across `grid`).
    - `stage_blob`: ordinary `.web` file whose grid is `(256,) * (d_s + d_a)`.
    Returns uint8 array of shape `grid + (d_out,)`.
    """
    state = np.asarray(state_levels, dtype=np.uint8)
    if state.ndim < 2:
        raise Refusal("shape_mismatch", f"state needs grid + (d_s,), got {state.shape}")
    if action_levels is None:
        joint = state
    else:
        act = np.asarray(action_levels, dtype=np.uint8)
        if act.ndim == 1:
            act = np.broadcast_to(act, state.shape[:-1] + (act.shape[0],))
        elif act.shape[:-1] != state.shape[:-1]:
            raise Refusal("shape_mismatch", f"action grid {act.shape[:-1]} != state grid {state.shape[:-1]}")
        joint = np.concatenate([state, act], axis=-1)

    w = web.unpack(stage_blob)
    want = (deep.LEVELS,) * joint.shape[-1]
    if w["grid"] != want:
        raise Refusal("bad_stage", f"interaction stage grid {w['grid']}, input channels need {want}")
    x = deep.AXIS[joint.reshape(-1, joint.shape[-1])]
    y = np.empty((len(x), w["d_out"]), np.uint8)
    for i in range(0, len(x), web.DECODE_ROWS):
        y[i : i + web.DECODE_ROWS] = web.exact_forward(x[i : i + web.DECODE_ROWS], w["params"], w["omega0"])
    return y.reshape(*state.shape[:-1], w["d_out"])


def blend_stage(alpha: float = 0.5, eps: float = deep.LUMA_EPS) -> bytes:
    """A hand-set 32-byte 2-input UAT interaction stage: `(state, action) -> (1 - alpha)*state + alpha*action`."""
    c = np.array([[1.0 - alpha], [alpha]], dtype=np.float64)
    return web.pack(
        (deep.LEVELS, deep.LEVELS),
        1,
        1,
        1,
        [eps * c, np.zeros(1), np.ones((1, 1)), np.zeros(1), np.full((1, 1), 1 / eps), np.zeros(1)],
    )


def _proof_hash(tag: bytes, *hex_parts: str) -> str:
    h = hashlib.sha256()
    h.update(tag)
    for part in hex_parts:
        h.update(_check_hex32(part, "proof part"))
    return h.hexdigest()


# --- Adversarial game: GENERATOR (Gödel machine) %vs% CRITIC (von Neumann machine) -------------------


@dataclass
class Proposal:
    """Untrusted candidate transition `Δ` + private `O_top` witness emitted by a Gödel-machine Generator."""

    kind: str
    delta: Dah
    witness: dict
    claimed_utility: tuple[float | None, float | None] | None = None


@dataclass(frozen=True)
class Verdict:
    """Deterministic judgment emitted by the von Neumann Critic."""

    admitted: bool
    kind: str
    refusal: str | None
    ox_bytes: bytes | None
    ox_sha256: str | None
    prev_root: str
    delta_root: str
    next_root: str
    max_rank: int
    next_dah: Dah
    witness_json: str | None


class Generator:
    """Gödel-machine Generator (`%GPU-RSI` role): proposes candidate self-rewrites, compositions, and interactions."""

    @staticmethod
    def propose_rewrite(
        prev: Dah,
        base_vid: str,
        base_blob: bytes,
        adapter_blob: bytes,
        media: np.ndarray,
    ) -> Proposal:
        """Propose a LoRA self-rewrite (`tune.merge`) upgrading `base_blob` to a higher-utility web."""
        if base_vid not in prev.vertices:
            raise Refusal("unknown_vertex", f"base vertex {base_vid} not in prev DAH")
        base_v = prev.vertices[base_vid]
        base_root = web.root(base_blob)
        adapter_root = tensor.root(adapter_blob)
        merged_blob = tune.merge(base_blob, adapter_blob)
        merged_root = web.root(merged_blob)

        u_before = compose.utility(web.exact_decode(base_blob), media)
        u_after = compose.utility(web.exact_decode(merged_blob), media)

        delta = Dah()
        delta.add_vertex(base_v)
        adapter_v = Vertex(id=f"adapter:{adapter_root[:16]}", rank=base_v.rank, payload_hash=adapter_root)
        adapter_vid = delta.add_vertex(adapter_v)
        merged_v = Vertex(id=f"web:{merged_root[:16]}", rank=base_v.rank + 1, payload_hash=merged_root)
        merged_vid = delta.add_vertex(merged_v)

        sources = tuple(sorted({base_vid, adapter_vid}))
        ph = _proof_hash(b"surface1-rewrite\x00", base_root, adapter_root, merged_root)
        delta.add_edge(Hyperedge(label="rewrite", sources=sources, targets=(merged_vid,), proof_hash=ph))

        return Proposal(
            kind="rewrite",
            delta=delta,
            witness={
                "base_vid": base_vid,
                "base_web": base_blob,
                "adapter": adapter_blob,
                "merged_web": merged_blob,
                "media": np.asarray(media, dtype=np.uint8),
            },
            claimed_utility=(u_before, u_after),
        )

    @staticmethod
    def propose_compose(
        prev: Dah,
        source_vid: str,
        input_blobs: list[bytes],
        stage_blobs: list[bytes],
        target: np.ndarray | None = None,
    ) -> Proposal:
        """Propose extending a deep net by one or more shallow UAT stages (`deep1` / `kline1`)."""
        if source_vid not in prev.vertices:
            raise Refusal("unknown_vertex", f"source vertex {source_vid} not in prev DAH")
        if not stage_blobs:
            raise Refusal("bad_stage", "compose needs at least one stage")
        src_v = prev.vertices[source_vid]
        full = list(input_blobs) + list(stage_blobs)
        levels_all = deep.compose(full)
        deep_text = deep.record(full)
        d_head = deep.head(deep_text)
        out_h = deep.out_root(levels_all[-1])

        u_before = compose.utility(deep.compose(input_blobs)[-1], target) if target is not None else None
        u_after = compose.utility(levels_all[-1], target) if target is not None else None

        delta = Dah()
        delta.add_vertex(src_v)
        src_vids = [source_vid]
        for sb in stage_blobs:
            sr = web.root(sb)
            sv = Vertex(id=f"web:{sr[:16]}", rank=src_v.rank, payload_hash=sr)
            src_vids.append(delta.add_vertex(sv))
        target_v = Vertex(id=f"deep:{d_head[:16]}", rank=src_v.rank + 1, payload_hash=out_h)
        target_vid = delta.add_vertex(target_v)

        delta.add_edge(
            Hyperedge(
                label="compose",
                sources=tuple(sorted(set(src_vids))),
                targets=(target_vid,),
                proof_hash=d_head,
            )
        )

        return Proposal(
            kind="compose",
            delta=delta,
            witness={
                "source_vid": source_vid,
                "inputs": list(input_blobs),
                "stages": list(stage_blobs),
                "target": None if target is None else np.asarray(target, dtype=np.uint8),
            },
            claimed_utility=(u_before, u_after),
        )

    @staticmethod
    def propose_interact(
        prev: Dah,
        state_vid: str,
        state_levels: np.ndarray,
        action_levels: np.ndarray | None,
        stage_blob: bytes,
    ) -> Proposal:
        """Propose an arbitrary UAT interaction step `(state, action) --stage_blob--> next_state`."""
        if state_vid not in prev.vertices:
            raise Refusal("unknown_vertex", f"state vertex {state_vid} not in prev DAH")
        state_v = prev.vertices[state_vid]
        state_arr = np.asarray(state_levels, dtype=np.uint8)
        act_arr = None if action_levels is None else np.asarray(action_levels, dtype=np.uint8)
        next_arr = interact(state_arr, act_arr, stage_blob)

        state_h = deep.out_root(state_arr)
        stage_r = web.root(stage_blob)
        next_h = deep.out_root(next_arr)
        act_h = ZERO32 if act_arr is None else deep.out_root(act_arr)

        delta = Dah()
        delta.add_vertex(state_v)
        src_vids = [state_vid]
        stage_v = Vertex(id=f"web:{stage_r[:16]}", rank=state_v.rank, payload_hash=stage_r)
        src_vids.append(delta.add_vertex(stage_v))
        if act_arr is not None:
            act_v = Vertex(id=f"action:{act_h[:16]}", rank=state_v.rank, payload_hash=act_h)
            src_vids.append(delta.add_vertex(act_v))

        next_v = Vertex(id=f"surface:{next_h[:16]}", rank=state_v.rank + 1, payload_hash=next_h)
        next_vid = delta.add_vertex(next_v)
        ph = _proof_hash(b"surface1-interact\x00", state_h, act_h, stage_r, next_h)
        delta.add_edge(
            Hyperedge(
                label="interact",
                sources=tuple(sorted(set(src_vids))),
                targets=(next_vid,),
                proof_hash=ph,
            )
        )

        return Proposal(
            kind="interact",
            delta=delta,
            witness={
                "state_vid": state_vid,
                "state_levels": state_arr,
                "action_levels": act_arr,
                "stage_web": stage_blob,
                "next_levels": next_arr,
            },
        )


class Critic:
    """Deterministic von Neumann Critic (`%CPU-web3` zkVM role): replays `O_top` witness and commits 112-byte `O(x)`."""

    @staticmethod
    def _validate_dah(d: Dah) -> None:
        """Re-check every vertex vid and every hyperedge invariant D1-D4 from scratch."""
        rebuilt = Dah()
        for k, v in d.vertices.items():
            if v.vid != k:
                raise Refusal("bad_surface", f"vertex vid mismatch for {v.id}")
            rebuilt.add_vertex(v)
        for k, e in d.edges.items():
            got = rebuilt.add_edge(e)
            if got != k:
                raise Refusal("bad_surface", f"edge eid mismatch for {e.label}")

    @classmethod
    def verify(
        cls,
        prev: Dah,
        proposal: Proposal,
        observer_tag: int = OBSERVER_ROOT,
        objective: np.ndarray | None = None,
    ) -> Verdict:
        """Verify an untrusted Generator proposal against `prev`. Raises `Refusal` on any violation.

        When `objective` is provided by the caller, the Critic evaluates the utility gate against `objective`
        rather than trusting the Generator's witness target/media.
        """
        if proposal.kind not in KINDS:
            raise Refusal("bad_surface", f"unknown proposal kind {proposal.kind!r}")
        cls._validate_dah(prev)
        cls._validate_dah(proposal.delta)
        if not proposal.delta.edges:
            raise Refusal("bad_surface", "proposal delta contains no hyperedges")

        w = proposal.witness
        if not isinstance(w, dict):
            raise Refusal("bad_surface", "proposal witness must be a dict")
        try:
            if proposal.kind == "rewrite":
                cls._verify_rewrite(prev, proposal.delta, w, objective=objective)
            elif proposal.kind == "compose":
                cls._verify_compose(prev, proposal.delta, w, objective=objective)
            else:
                cls._verify_interact(prev, proposal.delta, w)
        except (KeyError, TypeError, ValueError) as err:
            raise Refusal("bad_surface", f"malformed witness: {err}") from err

        nxt = prev.join(proposal.delta)
        cls._validate_dah(nxt)
        ox_bytes = ox(observer_tag, prev, proposal.delta)
        return Verdict(
            admitted=True,
            kind=proposal.kind,
            refusal=None,
            ox_bytes=ox_bytes,
            ox_sha256=hashlib.sha256(ox_bytes).hexdigest(),
            prev_root=prev.root(),
            delta_root=proposal.delta.root(),
            next_root=nxt.root(),
            max_rank=nxt.max_rank(),
            next_dah=nxt,
            witness_json=guest_witness(observer_tag, prev, proposal.delta),
        )

    @staticmethod
    def _verify_rewrite(prev: Dah, delta: Dah, w: dict, objective: np.ndarray | None = None) -> None:
        base_vid = w["base_vid"]
        if base_vid not in prev.vertices or base_vid not in delta.vertices:
            raise Refusal("unknown_vertex", f"base vertex {base_vid} missing")
        base_v = prev.vertices[base_vid]
        base_blob = w["base_web"]
        adapter_blob = w["adapter"]
        claimed_merged = w["merged_web"]
        media = np.asarray(w["media"] if objective is None else objective, dtype=np.uint8)

        base_root = web.root(base_blob)
        if base_v.payload_hash != base_root:
            raise Refusal("root_mismatch", f"base vertex payload != {base_root}")
        adapter_root = tensor.root(adapter_blob)
        replayed = tune.merge(base_blob, adapter_blob)
        merged_root = web.root(replayed)
        if merged_root != web.root(claimed_merged):
            raise Refusal("mismatch", "merged web does not replay from base + adapter")

        u_before = compose.utility(web.exact_decode(base_blob), media)
        u_after = compose.utility(web.exact_decode(replayed), media)
        if not compose.rises(u_after, u_before):
            raise Refusal("no_gain", f"rewrite utility did not rise ({u_before} -> {u_after})")

        expected = Dah()
        expected.add_vertex(base_v)
        adapter_vid = expected.add_vertex(Vertex(id=f"adapter:{adapter_root[:16]}", rank=base_v.rank, payload_hash=adapter_root))
        merged_vid = expected.add_vertex(Vertex(id=f"web:{merged_root[:16]}", rank=base_v.rank + 1, payload_hash=merged_root))
        want_ph = _proof_hash(b"surface1-rewrite\x00", base_root, adapter_root, merged_root)
        expected.add_edge(Hyperedge(label="rewrite", sources=tuple(sorted({base_vid, adapter_vid})), targets=(merged_vid,), proof_hash=want_ph))
        if delta != expected:
            raise Refusal("mismatch", "rewrite delta does not match replayed witness")

    @staticmethod
    def _verify_compose(prev: Dah, delta: Dah, w: dict, objective: np.ndarray | None = None) -> None:
        source_vid = w["source_vid"]
        if source_vid not in prev.vertices or source_vid not in delta.vertices:
            raise Refusal("unknown_vertex", f"source vertex {source_vid} missing")
        src_v = prev.vertices[source_vid]
        inputs = w["inputs"]
        stages = w["stages"]
        target = w.get("target") if objective is None else np.asarray(objective, dtype=np.uint8)
        if not inputs or not stages:
            raise Refusal("bad_stage", "compose witness requires inputs and stages")

        prev_levels = deep.compose(inputs)
        want_src_payload = web.root(inputs[0]) if src_v.id.startswith("web:") else deep.out_root(prev_levels[-1])
        if src_v.payload_hash != want_src_payload:
            raise Refusal("root_mismatch", f"source vertex payload != {want_src_payload}")

        full = list(inputs) + list(stages)
        full_levels = deep.compose(full)
        d_head = deep.head(deep.record(full))
        out_h = deep.out_root(full_levels[-1])

        if target is not None:
            u_before = compose.utility(prev_levels[-1], target)
            u_after = compose.utility(full_levels[-1], target)
            if not compose.rises(u_after, u_before):
                raise Refusal("no_gain", f"compose utility did not rise ({u_before} -> {u_after})")

        expected = Dah()
        expected.add_vertex(src_v)
        src_vids = [source_vid]
        for sb in stages:
            sr = web.root(sb)
            src_vids.append(expected.add_vertex(Vertex(id=f"web:{sr[:16]}", rank=src_v.rank, payload_hash=sr)))
        target_vid = expected.add_vertex(Vertex(id=f"deep:{d_head[:16]}", rank=src_v.rank + 1, payload_hash=out_h))
        expected.add_edge(Hyperedge(label="compose", sources=tuple(sorted(set(src_vids))), targets=(target_vid,), proof_hash=d_head))
        if delta != expected:
            raise Refusal("mismatch", "compose delta does not match replayed witness")

    @staticmethod
    def _verify_interact(prev: Dah, delta: Dah, w: dict) -> None:
        state_vid = w["state_vid"]
        if state_vid not in prev.vertices or state_vid not in delta.vertices:
            raise Refusal("unknown_vertex", f"state vertex {state_vid} missing")
        state_v = prev.vertices[state_vid]
        state_arr = np.asarray(w["state_levels"], dtype=np.uint8)
        act_arr = None if w.get("action_levels") is None else np.asarray(w["action_levels"], dtype=np.uint8)
        stage_blob = w["stage_web"]
        claimed_next = np.asarray(w["next_levels"], dtype=np.uint8)

        state_h = deep.out_root(state_arr)
        if state_v.payload_hash != state_h:
            raise Refusal("root_mismatch", f"state vertex payload != {state_h}")
        replayed = interact(state_arr, act_arr, stage_blob)
        next_h = deep.out_root(replayed)
        if next_h != deep.out_root(claimed_next):
            raise Refusal("mismatch", "interaction next_levels does not replay")

        act_h = ZERO32 if act_arr is None else deep.out_root(act_arr)
        stage_r = web.root(stage_blob)
        expected = Dah()
        expected.add_vertex(state_v)
        src_vids = [state_vid]
        src_vids.append(expected.add_vertex(Vertex(id=f"web:{stage_r[:16]}", rank=state_v.rank, payload_hash=stage_r)))
        if act_arr is not None:
            src_vids.append(expected.add_vertex(Vertex(id=f"action:{act_h[:16]}", rank=state_v.rank, payload_hash=act_h)))
        next_vid = expected.add_vertex(Vertex(id=f"surface:{next_h[:16]}", rank=state_v.rank + 1, payload_hash=next_h))
        want_ph = _proof_hash(b"surface1-interact\x00", state_h, act_h, stage_r, next_h)
        expected.add_edge(Hyperedge(label="interact", sources=tuple(sorted(set(src_vids))), targets=(next_vid,), proof_hash=want_ph))
        if delta != expected:
            raise Refusal("mismatch", "interact delta does not match replayed witness")


def play(
    init: Dah,
    proposals: list[Proposal],
    observer_tag: int = OBSERVER_ROOT,
    objectives: list[np.ndarray | None] | None = None,
) -> tuple[Dah, list[Verdict]]:
    """Run a multi-round `Generator %vs% Critic` match. Admitted proposals join via `⊔`; refused ones leave state unchanged."""
    cur = init.copy()
    verdicts: list[Verdict] = []
    if objectives is not None and len(objectives) != len(proposals):
        raise Refusal("bad_surface", "objectives length must match proposals length")
    for i, p in enumerate(proposals):
        obj = None if objectives is None else objectives[i]
        try:
            v = Critic.verify(cur, p, observer_tag=observer_tag, objective=obj)
            cur = v.next_dah
            verdicts.append(v)
        except Refusal as err:
            verdicts.append(
                Verdict(
                    admitted=False,
                    kind=p.kind if p.kind in KINDS else "rewrite",
                    refusal=err.code,
                    ox_bytes=None,
                    ox_sha256=None,
                    prev_root=cur.root(),
                    delta_root=p.delta.root(),
                    next_root=cur.root(),
                    max_rank=cur.max_rank(),
                    next_dah=cur.copy(),
                    witness_json=None,
                )
            )
    return cur, verdicts


# --- surface1 canonical text format ------------------------------------------------------------------


def record(dah: Dah, verdicts: list[Verdict]) -> str:
    """Serialize a DAH state and match transcript into canonical `surface1` text."""
    Critic._validate_dah(dah)
    lines = [f"%surface1 version={DAH_VERSION} vertices={len(dah.vertices)} edges={len(dah.edges)} rounds={len(verdicts)}"]
    for k in sorted(dah.vertices):
        v = dah.vertices[k]
        line = f"%vertex {v.id} rank={v.rank} payload={v.payload_hash} vid={k}"
        if not VERTEX_RE.fullmatch(line):
            raise Refusal("bad_surface", f"vertex id {v.id!r} violates surface1 grammar")
        lines.append(line)
    for k in sorted(dah.edges):
        e = dah.edges[k]
        line = f"%edge {e.label} sources={','.join(e.sources)} targets={','.join(e.targets)} proof={e.proof_hash} eid={k}"
        if not EDGE_RE.fullmatch(line):
            raise Refusal("bad_surface", f"edge label {e.label!r} violates surface1 grammar")
        lines.append(line)
    for i, vd in enumerate(verdicts):
        tag = "admitted" if vd.admitted else f"refused:{vd.refusal}"
        ox_s = vd.ox_bytes.hex() if vd.ox_bytes is not None else "none"
        line = f"%round {i} kind={vd.kind} verdict={tag} ox={ox_s}"
        if not ROUND_RE.fullmatch(line):
            raise Refusal("bad_surface", f"round {i} violates surface1 grammar")
        lines.append(line)
    lines.append(f"%dah {dah.root()} max_rank={dah.max_rank()}")
    return "\n".join(lines) + "\n"


def parse(text: str) -> tuple[Dah, list[tuple[str, str, bytes | None]], str, int]:
    """Parse `surface1` text and verify every vid, eid, D1-D4 invariant, and `%dah` root."""
    if not text.endswith("\n") or "\r" in text:
        raise Refusal("bad_surface", "lines must end with LF")
    lines = text[:-1].split("\n")
    m = HEADER_RE.fullmatch(lines[0])
    if not m:
        raise Refusal("bad_surface", "header line")
    nv, ne, nr = int(m[1]), int(m[2]), int(m[3])
    if len(lines) != 1 + nv + ne + nr + 1:
        raise Refusal("bad_surface", "line count mismatch")

    dah = Dah()
    prev_vid = ""
    pos = 1
    for _ in range(nv):
        vm = VERTEX_RE.fullmatch(lines[pos])
        if not vm:
            raise Refusal("bad_surface", f"vertex line {pos}")
        v = Vertex(id=vm[1], rank=int(vm[2]), payload_hash=vm[3])
        got_vid = v.vid
        if got_vid != vm[4] or got_vid <= prev_vid:
            raise Refusal("bad_surface", f"vertex vid order or hash at line {pos}")
        dah.add_vertex(v)
        prev_vid = got_vid
        pos += 1

    prev_eid = ""
    for _ in range(ne):
        em = EDGE_RE.fullmatch(lines[pos])
        if not em:
            raise Refusal("bad_surface", f"edge line {pos}")
        e = Hyperedge(
            label=em[1],
            sources=tuple(em[2].split(",")),
            targets=tuple(em[3].split(",")),
            proof_hash=em[4],
        )
        got_eid = dah.add_edge(e)
        if got_eid != em[5] or got_eid <= prev_eid:
            raise Refusal("bad_surface", f"edge eid order or hash at line {pos}")
        prev_eid = got_eid
        pos += 1

    rounds: list[tuple[str, str, bytes | None]] = []
    for i in range(nr):
        rm = ROUND_RE.fullmatch(lines[pos])
        if not rm or int(rm[1]) != i:
            raise Refusal("bad_surface", f"round line {pos}")
        verdict_s, ox_s = rm[3], rm[4]
        if verdict_s == "admitted" and ox_s == "none":
            raise Refusal("bad_surface", f"admitted round {i} missing O(x)")
        if verdict_s.startswith("refused:") and ox_s != "none":
            raise Refusal("bad_surface", f"refused round {i} must have ox=none")
        ox_b = None if ox_s == "none" else bytes.fromhex(ox_s)
        if ox_b is not None:
            if len(ox_b) != OX_LEN or struct.unpack(">I", ox_b[:4])[0] != DAH_VERSION:
                raise Refusal("bad_surface", f"round {i} invalid O(x) header")
        rounds.append((rm[2], verdict_s, ox_b))
        pos += 1

    dm = DAH_RE.fullmatch(lines[pos])
    if not dm:
        raise Refusal("bad_surface", "dah line")
    want_root, want_rank = dah.root(), dah.max_rank()
    if dm[1] != want_root or int(dm[2]) != want_rank:
        raise Refusal("bad_head", f"dah root is {want_root} max_rank={want_rank}")
    return dah, rounds, want_root, want_rank


def head(text: str) -> str:
    """Validate `surface1` text and return its `%dah` root."""
    return parse(text)[2]


# --- CLI ---------------------------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="surface", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("head", help="check a surface1 record and print its %dah root").add_argument("surface")
    v = sub.add_parser("check", help="check a surface1 record; print root, vertices, edges, rounds")
    v.add_argument("surface")
    a = ap.parse_args(argv)
    try:
        text = Path(a.surface).read_bytes().decode("ascii")
        if a.cmd == "head":
            print(head(text))
        else:
            dah, rounds, r, mr = parse(text)
            admitted = sum(1 for _, vd, _ in rounds if vd == "admitted")
            print(f"dah {r} max_rank {mr} vertices {len(dah.vertices)} edges {len(dah.edges)} admitted {admitted}/{len(rounds)}")
    except (Refusal, UnicodeDecodeError) as err:
        print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
