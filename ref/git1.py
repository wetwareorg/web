"""Reference implementation of the git/1 canonical byte formats."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable

from blake3 import blake3

Hash = Callable[[bytes], bytes]
ID_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,128}$")


def b3(data: bytes) -> bytes:
    return blake3(data).digest()


def _hash(data: bytes, digest: Hash) -> bytes:
    result = digest(data)
    if len(result) != 32:
        raise ValueError("hash function must return 32 bytes")
    return result


def lp(data: bytes) -> bytes:
    if len(data) > 0xFFFFFFFF:
        raise ValueError("length exceeds u32")
    return len(data).to_bytes(4, "big") + data


def _u64(value: int) -> bytes:
    if isinstance(value, bool) or not 0 <= value <= 0xFFFFFFFFFFFFFFFF:
        raise ValueError("rank or counter is outside u64")
    return value.to_bytes(8, "big")


@dataclass(frozen=True)
class Vertex:
    id: str
    rank: int
    payload: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not ID_RE.fullmatch(self.id):
            raise ValueError("invalid vertex id")
        self.id.encode("utf-8")
        _u64(self.rank)
        if not isinstance(self.payload, bytes) or len(self.payload) != 32:
            raise ValueError("payload must be 32 bytes")

    def vid(self, digest: Hash = b3) -> bytes:
        return _hash(
            b"git-v/1\0"
            + lp(self.id.encode("utf-8"))
            + _u64(self.rank)
            + self.payload,
            digest,
        )


@dataclass(frozen=True)
class Ref:
    vid: bytes
    rank: int

    def __post_init__(self) -> None:
        if not isinstance(self.vid, bytes) or len(self.vid) != 32:
            raise ValueError("reference vid must be 32 bytes")
        _u64(self.rank)


@dataclass(frozen=True)
class Edge:
    label: str
    src: tuple[Ref, ...]
    tgt: tuple[Ref, ...]
    proof: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.label, str):
            raise ValueError("edge label must be a string")
        self.label.encode("utf-8")
        if not isinstance(self.src, tuple) or any(not isinstance(r, Ref) for r in self.src):
            raise ValueError("edge src must be a tuple of Ref")
        if not isinstance(self.tgt, tuple) or any(not isinstance(r, Ref) for r in self.tgt):
            raise ValueError("edge tgt must be a tuple of Ref")
        if not isinstance(self.proof, bytes) or len(self.proof) != 32:
            raise ValueError("proof must be 32 bytes")

    def eid(self, digest: Hash = b3) -> bytes:
        def refs(values: tuple[Ref, ...]) -> bytes:
            ordered = sorted(values, key=lambda ref: ref.vid)
            return len(ordered).to_bytes(4, "big") + b"".join(
                ref.vid + _u64(ref.rank) for ref in ordered
            )

        return _hash(
            b"git-e/1\0"
            + lp(self.label.encode("utf-8"))
            + refs(self.src)
            + refs(self.tgt)
            + self.proof,
            digest,
        )


@dataclass(frozen=True)
class Graph:
    vertices: tuple[Vertex, ...] = ()
    edges: tuple[Edge, ...] = ()


class Refusal(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _validate_edge_shapes(edges: Iterable[Edge]) -> None:
    for edge in edges:
        if not edge.src:
            raise Refusal("empty_sources")
        if not edge.tgt:
            raise Refusal("empty_targets")
        for refs in (edge.src, edge.tgt):
            keys = [ref.vid for ref in refs]
            if keys != sorted(keys) or len(set(keys)) != len(keys):
                raise Refusal("unsorted_or_dup")


def join(left: Graph, right: Graph, digest: Hash = b3) -> Graph:
    vertices: dict[bytes, Vertex] = {}
    for vertex in left.vertices + right.vertices:
        key = vertex.vid(digest)
        previous = vertices.get(key)
        if previous is not None and previous != vertex:
            raise Refusal("collision")
        vertices[key] = vertex
    edges: dict[bytes, Edge] = {}
    for edge in left.edges + right.edges:
        key = edge.eid(digest)
        previous_edge = edges.get(key)
        if previous_edge is not None and previous_edge != edge:
            raise Refusal("collision")
        edges[key] = edge
    return Graph(
        tuple(vertices[key] for key in sorted(vertices)),
        tuple(edges[key] for key in sorted(edges)),
    )


def validate(graph: Graph, digest: Hash = b3) -> None:
    vertices: dict[bytes, Vertex] = {}
    for vertex in graph.vertices:
        key = vertex.vid(digest)
        previous = vertices.get(key)
        if previous is not None and previous != vertex:
            raise Refusal("collision")
        vertices[key] = vertex

    _validate_edge_shapes(graph.edges)

    seen_edges: dict[bytes, Edge] = {}
    for edge in graph.edges:
        edge_key = edge.eid(digest)
        previous_edge = seen_edges.get(edge_key)
        if previous_edge is not None and previous_edge != edge:
            raise Refusal("collision")
        seen_edges[edge_key] = edge

        all_refs = edge.src + edge.tgt
        if any(ref.vid not in vertices for ref in all_refs):
            raise Refusal("unknown_vertex")
        if any(vertices[ref.vid].rank != ref.rank for ref in all_refs):
            raise Refusal("rank_mismatch")
        max_src_rank = max(source.rank for source in edge.src)
        if any(target.rank <= max_src_rank for target in edge.tgt):
            raise Refusal("rank_violation")


def join_validated(left: Graph, delta: Graph, digest: Hash = b3) -> Graph:
    _validate_edge_shapes(left.edges)
    _validate_edge_shapes(delta.edges)
    result = join(left, delta, digest)
    validate(result, digest)
    return result


def _key_bit(key: bytes, depth: int) -> int:
    return (key[depth // 8] >> (7 - depth % 8)) & 1


def _split_depth(first: bytes, last: bytes, depth: int) -> int:
    for d in range(depth, 256):
        if _key_bit(first, d) != _key_bit(last, d):
            return d
    raise ValueError("duplicate trie keys cannot split")


def trie(keys: Iterable[bytes], digest: Hash = b3) -> bytes:
    values = sorted(set(keys))
    if any(not isinstance(key, bytes) or len(key) != 32 for key in values):
        raise ValueError("trie keys must be 32 bytes")

    def tree(start: int, end: int, depth: int) -> bytes:
        if start == end:
            return bytes(32)
        if start + 1 == end:
            return _hash(b"git-leaf/1\0" + values[start], digest)
        split = _split_depth(values[start], values[end - 1], depth)
        lo, hi = start + 1, end
        while lo < hi:
            mid = (lo + hi) // 2
            if _key_bit(values[mid], split):
                hi = mid
            else:
                lo = mid + 1
        return _hash(
            b"git-node/1\0" + tree(start, lo, split + 1) + tree(lo, end, split + 1),
            digest,
        )

    return tree(0, len(values), 0)


def prove(keys: Iterable[bytes], target: bytes, digest: Hash = b3) -> list[tuple[int, bytes]] | None:
    """Return bottom-up `(side, sibling_root)` inclusion proof for `target`, or `None` if absent."""
    if not isinstance(target, bytes) or len(target) != 32:
        raise ValueError("target key must be 32 bytes")
    values = sorted(set(keys))
    if any(not isinstance(key, bytes) or len(key) != 32 for key in values):
        raise ValueError("trie keys must be 32 bytes")
    if target not in values:
        return None

    def build(start: int, end: int, depth: int) -> tuple[bytes, list[tuple[int, bytes]] | None]:
        if start == end:
            return bytes(32), None
        if start + 1 == end:
            leaf = _hash(b"git-leaf/1\0" + values[start], digest)
            return leaf, ([] if values[start] == target else None)
        split = _split_depth(values[start], values[end - 1], depth)
        lo, hi = start + 1, end
        while lo < hi:
            mid = (lo + hi) // 2
            if _key_bit(values[mid], split):
                hi = mid
            else:
                lo = mid + 1
        left_root, left_path = build(start, lo, split + 1)
        right_root, right_path = build(lo, end, split + 1)
        node_root = _hash(b"git-node/1\0" + left_root + right_root, digest)
        if left_path is not None:
            left_path.append((0, right_root))
            return node_root, left_path
        if right_path is not None:
            right_path.append((1, left_root))
            return node_root, right_path
        return node_root, None

    _, path = build(0, len(values), 0)
    return path


def verify_proof(
    key: bytes,
    proof: Iterable[tuple[int, bytes]],
    expected_root: bytes,
    digest: Hash = b3,
) -> bool:
    """Verify a bottom-up `(side, sibling_root)` inclusion proof against `expected_root`."""
    if not isinstance(key, bytes) or len(key) != 32:
        return False
    if not isinstance(expected_root, bytes) or len(expected_root) != 32:
        return False
    steps = list(proof)
    if len(steps) > 256:
        return False
    current = _hash(b"git-leaf/1\0" + key, digest)
    for side, sibling in steps:
        if side not in (0, 1) or isinstance(side, bool) or not isinstance(sibling, bytes) or len(sibling) != 32:
            return False
        left, right = (current, sibling) if side == 0 else (sibling, current)
        current = _hash(b"git-node/1\0" + left + right, digest)
    return current == expected_root


def root(graph: Graph, digest: Hash = b3) -> bytes:
    vertex_ids = [vertex.vid(digest) for vertex in graph.vertices]
    edge_ids = [edge.eid(digest) for edge in graph.edges]
    return _hash(
        b"git-root/1\0" + trie(vertex_ids, digest) + trie(edge_ids, digest),
        digest,
    )


def step(previous: Graph, delta: Graph, digest: Hash = b3) -> bytes:
    validate(previous, digest)
    next_graph = join_validated(previous, delta, digest)
    maximum = max((vertex.rank for vertex in next_graph.vertices), default=0)
    return (
        b"git1"
        + root(previous, digest)
        + root(delta, digest)
        + root(next_graph, digest)
        + _u64(maximum)
    )


def vertex_refs(vertices: Iterable[Vertex], digest: Hash = b3) -> tuple[Ref, ...]:
    return tuple(sorted((Ref(vertex.vid(digest), vertex.rank) for vertex in vertices), key=lambda ref: ref.vid))
