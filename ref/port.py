"""Reference implementation of flat port1 edges and receiver-side `web1` Q30 replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import deep  # noqa: E402
import web  # noqa: E402

COMBINE_NONE = 0
COMBINE_ID = 1
COMBINE_CAT = 2
COMBINE_MAX = 3


def sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def lp32(values: list[bytes]) -> bytes:
    if len(values) > 0xFFFFFFFF or any(len(value) != 32 for value in values):
        raise ValueError("lp32 requires a u32 count of 32-byte values")
    return len(values).to_bytes(4, "big") + b"".join(values)


@dataclass(frozen=True)
class Edge:
    src: bytes
    dst: bytes
    out: bytes
    iface: bytes
    combine: int

    def __post_init__(self) -> None:
        if any(len(value) != 32 for value in (self.src, self.dst, self.out, self.iface)):
            raise ValueError("edge hashes must be 32 bytes")
        if self.combine not in (COMBINE_NONE, COMBINE_ID, COMBINE_CAT, COMBINE_MAX):
            raise ValueError("invalid combine value")

    def encode(self) -> bytes:
        return self.src + self.dst + self.out + self.iface + bytes((self.combine,))

    @property
    def id(self) -> bytes:
        return sha256(b"port1\0" + self.encode())


class Refusal(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


RECORD_RE = re.compile(r"%port1 version=1 edge=([0-9a-f]{258})\n")


def record(edge: Edge) -> str:
    return f"%port1 version=1 edge={edge.encode().hex()}\n"


def parse_record(text: str) -> Edge:
    match = RECORD_RE.fullmatch(text)
    if not match:
        raise Refusal("bad_edge")
    raw = bytes.fromhex(match[1])
    try:
        return Edge(raw[:32], raw[32:64], raw[64:96], raw[96:128], raw[128])
    except ValueError as error:
        raise Refusal("bad_edge") from error


def make_edge(src: bytes, iface: bytes, combine: int, levels: bytes) -> Edge:
    out = sha256(levels)
    dst = sha256(b"port1\0" + src + iface + bytes((combine,)) + out)
    return Edge(src, dst, out, iface, combine)


def join_edges(*sets: set[bytes] | frozenset[bytes]) -> frozenset[bytes]:
    result: set[bytes] = set()
    for edges in sets:
        result.update(edges)
    return frozenset(result)


def verify_pin(iface: bytes, pins: Mapping[bytes, bytes]) -> bytes:
    """Resolve and canonically unpack a receiver-pinned `web1` shallow network.

    The SHA-256 `iface` digest is a cache key; canonical `web1` parsing and local
    Q30 evaluation are the post-quantum check. Non-`web1` pins refuse `bad_weight`.
    """
    if iface not in pins:
        raise Refusal("unpinned")
    stage_blob = pins[iface]
    if sha256(stage_blob) != iface:
        raise Refusal("root_mismatch")
    try:
        web.unpack(stage_blob)
    except web.Refusal as error:
        raise Refusal("bad_weight") from error
    return stage_blob


def verify_edge(edge: Edge, levels: bytes) -> None:
    if sha256(levels) != edge.out:
        raise Refusal("mismatch")
    expected_dst = sha256(
        b"port1\0" + edge.src + edge.iface + bytes((edge.combine,)) + edge.out
    )
    if expected_dst != edge.dst:
        raise Refusal("bad_head")


def join_cut(
    edges: list[Edge],
    levels_by_id: Mapping[bytes, bytes],
    pins: Mapping[bytes, bytes],
    attached_weights: Mapping[bytes, bytes] | None = None,
    expected_combine: int | None = None,
    trust_cone: Collection[bytes] | None = None,
) -> tuple[bytes, bytes]:
    if not edges:
        raise Refusal("no_head")
    unique = {edge.id: edge for edge in edges}
    ordered = [unique[key] for key in sorted(unique)]
    first = ordered[0]
    combine = first.combine if expected_combine is None else expected_combine
    if combine not in (COMBINE_NONE, COMBINE_ID, COMBINE_CAT, COMBINE_MAX):
        raise Refusal("combine_conflict")
    if any(edge.combine != combine for edge in ordered):
        raise Refusal("combine_conflict")
    if any(edge.iface != first.iface for edge in ordered):
        raise Refusal("root_mismatch")
    for edge in ordered:
        if attached_weights is not None and edge.id in attached_weights:
            if sha256(attached_weights[edge.id]) != edge.iface:
                raise Refusal("root_mismatch")
    verify_pin(first.iface, pins)
    if trust_cone is not None:
        cone = set(trust_cone)
        if any(edge.src not in cone for edge in ordered):
            raise Refusal("unpinned")

    edge_levels: list[bytes] = []
    for edge in ordered:
        levels = levels_by_id.get(edge.id)
        if levels is None:
            raise Refusal("mismatch")
        verify_edge(edge, levels)
        edge_levels.append(levels)

    if combine in (COMBINE_NONE, COMBINE_ID) and len(ordered) > 1:
        raise Refusal("no_head")
    if combine in (COMBINE_NONE, COMBINE_ID):
        joined_levels = edge_levels[0]
    elif combine == COMBINE_CAT:
        joined_levels = b"".join(edge_levels)
    else:
        lengths = {len(levels) for levels in edge_levels}
        if len(lengths) != 1:
            raise Refusal("mismatch")
        joined_levels = bytes(
            max(values) for values in zip(*edge_levels, strict=True)
        )

    head = sha256(
        b"port1-join\0"
        + bytes((combine,))
        + lp32([edge.id for edge in ordered])
        + sha256(joined_levels)
    )
    return head, joined_levels


def replay(
    edge: Edge,
    src_levels: np.ndarray,
    pins: Mapping[bytes, bytes],
    attached_weights: Mapping[bytes, bytes] | None = None,
) -> np.ndarray:
    if attached_weights is not None and edge.id in attached_weights:
        if sha256(attached_weights[edge.id]) != edge.iface:
            raise Refusal("root_mismatch")
    stage_blob = verify_pin(edge.iface, pins)
    levels = deep.apply_stage(stage_blob, src_levels)
    raw_levels = np.ascontiguousarray(levels, dtype=np.uint8).tobytes()
    verify_edge(edge, raw_levels)
    return levels


def replay_cut(
    edges: list[Edge],
    src_levels_by_id: Mapping[bytes, bytes | np.ndarray],
    pins: Mapping[bytes, bytes],
    expected_combine: int,
    attached_weights: Mapping[bytes, bytes] | None = None,
    trust_cone: Collection[bytes] | None = None,
) -> tuple[bytes, bytes]:
    """Evaluate the receiver-pinned `web1` stage via Q30 `exact_forward` and join."""
    if not edges:
        raise Refusal("no_head")
    first = edges[0]
    stage_blob = verify_pin(first.iface, pins)
    d_in = len(web.unpack(stage_blob)["grid"])
    replayed: dict[bytes, bytes] = {}
    for edge in edges:
        raw_src = src_levels_by_id.get(edge.id)
        if raw_src is None:
            raise Refusal("mismatch")
        if isinstance(raw_src, (bytes, bytearray)):
            if not raw_src or len(raw_src) % d_in != 0:
                raise Refusal("mismatch")
            src_arr = np.frombuffer(raw_src, dtype=np.uint8).reshape(-1, d_in)
        else:
            src_arr = np.asarray(raw_src, dtype=np.uint8)
        try:
            levels = deep.apply_stage(stage_blob, src_arr)
        except web.Refusal as error:
            raise Refusal("mismatch") from error
        replayed[edge.id] = np.ascontiguousarray(levels, dtype=np.uint8).tobytes()
    return join_cut(
        edges,
        replayed,
        pins,
        attached_weights=attached_weights,
        expected_combine=expected_combine,
        trust_cone=trust_cone,
    )


def verify_sample(path: str | Path) -> tuple[Edge, np.ndarray, bytes, bytes]:
    sample_path = Path(path).resolve()
    text_bytes = sample_path.read_bytes()
    text = text_bytes.decode("ascii")
    pins_doc = json.loads((ROOT / "web.json").read_text(encoding="utf-8"))
    pin = next(
        (
            item
            for item in pins_doc["port"]["records"]
            if (ROOT / item["path"]).resolve() == sample_path
        ),
        None,
    )
    if pin is None or hashlib.sha256(text_bytes).hexdigest() != pin["sha256"]:
        raise Refusal("mismatch")
    edge = parse_record(text)
    if edge.id.hex() != pin["edge_id"] or edge.dst.hex() != pin["dst"]:
        raise Refusal("bad_head")
    source = next(
        (
            item
            for item in pins_doc["composition"]["deep"]
            if item["head"] == edge.src.hex()
        ),
        None,
    )
    if source is None or source["head"] != pin["head"]:
        raise Refusal("root_mismatch")
    source_text = (ROOT / source["path"]).read_text(encoding="ascii")
    source_blobs = [(ROOT / stage["path"]).read_bytes() for stage in source["stages"]]
    source_head = deep.verify(source_text, source_blobs)
    if source_head != edge.src.hex():
        raise Refusal("root_mismatch")
    src_levels = deep.compose(source_blobs)[-1]
    stage_blob = (ROOT / pin["iface_path"]).read_bytes()
    if web.root(stage_blob) != edge.iface.hex():
        raise Refusal("root_mismatch")
    levels = replay(edge, src_levels, {edge.iface: stage_blob})
    raw_levels = np.ascontiguousarray(levels, dtype=np.uint8).tobytes()
    head, _ = join_cut(
        [edge],
        {edge.id: raw_levels},
        {edge.iface: stage_blob},
        expected_combine=edge.combine,
    )
    return edge, levels, raw_levels, head


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="port", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    verify = sub.add_parser("verify", help="replay a pinned port1 edge")
    verify.add_argument("sample")
    args = ap.parse_args(argv)
    try:
        edge, _, _, head = verify_sample(args.sample)
        print(f"edge_id={edge.id.hex()} dst={edge.dst.hex()} head={head.hex()}")
    except (Refusal, web.Refusal, UnicodeDecodeError, OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
