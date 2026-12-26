"""Reference implementation of the §22 HTTP agent-messaging channel (`http428`).

Binds `web1`, `port1`, `tmap1`, `bit/1`, and §21 declared views to standard HTTP
and DNS primitives (RFC 6585, RFC 8288, RFC 8941, RFC 9110, RFC 9460, RFC 9530,
RFC 10008) with zero wire signatures and receiver-side Q30 replay.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Callable, Collection, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import port  # noqa: E402
import web  # noqa: E402

MEDIA_WEB1 = "application/vnd.wetware.web1"
MEDIA_WEB_LEGACY = "application/vnd.web"
MEDIA_PORT1 = "application/vnd.wetware.port1"
MEDIA_TMAP1 = "application/vnd.wetware.tmap1"
MEDIA_PNG = "image/png"
MEDIA_JSON = "application/json"

ACCEPT_QUERY_VALUE = f'"{MEDIA_PORT1}", "{MEDIA_WEB1}"'

SVCB_PRIVATE_KEY_MIN = 65280
SVCB_PRIVATE_KEY_MAX = 65534
SVCB_UDP_BUDGET = 512

# RFC 8941 Structured Fields dictionary member with a Byte Sequence value:
# key=:base64:  (parameters after ';' are permitted by RFC 8941 and ignored here)
_SF_KEY_RE = re.compile(r"^[a-z*][a-z0-9_\-.*]*$")
_SF_BYTES_RE = re.compile(r"^:([A-Za-z0-9+/=]*):$")
_FORBIDDEN_HEADER_PREFIXES = ("authorization", "x-signature", "signature", "payment-")


class Refusal(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _ci_get(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target:
            return value
    return None


def _reject_forbidden_headers(headers: Mapping[str, str]) -> None:
    for key in headers:
        low = key.lower()
        if any(low == p or low.startswith(p) for p in _FORBIDDEN_HEADER_PREFIXES):
            raise Refusal("bad_digest")


def _canonical_json(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def format_repr_digest(data: bytes, alg: str = "sha-256") -> str:
    """Format an RFC 9530 / RFC 8941 Repr-Digest header for `data`."""
    if alg != "sha-256":
        raise Refusal("bad_digest")
    digest = hashlib.sha256(data).digest()
    encoded = base64.b64encode(digest).decode("ascii")
    return f"sha-256=:{encoded}:"


def parse_repr_digest(header: str, alg: str = "sha-256") -> bytes:
    """Parse an RFC 9530 / RFC 8941 Repr-Digest dictionary and extract `alg`."""
    if not isinstance(header, str) or not header.strip():
        raise Refusal("bad_digest")
    found: bytes | None = None
    for raw_member in header.split(","):
        member = raw_member.strip()
        if not member or "=" not in member:
            raise Refusal("bad_digest")
        key_part, val_part = member.split("=", 1)
        key = key_part.strip()
        if not _SF_KEY_RE.fullmatch(key):
            raise Refusal("bad_digest")
        val_core = val_part.split(";", 1)[0].strip()
        match = _SF_BYTES_RE.fullmatch(val_core)
        if not match:
            raise Refusal("bad_digest")
        b64 = match.group(1)
        try:
            raw = base64.b64decode(b64.encode("ascii"), validate=True)
        except Exception as error:
            raise Refusal("bad_digest") from error
        if base64.b64encode(raw).decode("ascii") != b64:
            raise Refusal("bad_digest")
        if key == alg:
            if len(raw) != 32 or found is not None:
                raise Refusal("bad_digest")
            found = raw
    if found is None:
        raise Refusal("bad_digest")
    return found


def verify_repr_digest(header: str | None, data: bytes) -> bytes:
    """Verify RFC 9530 sha-256 Repr-Digest against exact payload bytes."""
    if header is None:
        raise Refusal("bad_digest")
    claimed = parse_repr_digest(header, "sha-256")
    actual = hashlib.sha256(data).digest()
    if claimed != actual:
        raise Refusal("root_mismatch")
    return actual


def challenge_428(
    iface: bytes,
    combine: int,
    *,
    trust_cone_required: bool | None = None,
    bit1_challenge: dict | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Build a canonical HTTP 428 Precondition Required response (RFC 6585)."""
    if not isinstance(iface, bytes) or len(iface) != 32:
        raise ValueError("iface must be 32 bytes")
    if isinstance(combine, bool) or combine not in port.VALID_COMBINES:
        raise ValueError("invalid combine mode")
    if trust_cone_required is None:
        trust_cone_required = combine == port.COMBINE_MAX
    payload: dict[str, object] = {
        "channel": "http428",
        "combine": combine,
        "iface": iface.hex(),
        "precondition": "port1",
        "trust_cone_required": bool(trust_cone_required),
    }
    if bit1_challenge is not None:
        payload["bit1"] = {
            "challenge": str(bit1_challenge["challenge"]),
            "min_bits": int(bit1_challenge["min_bits"]),
            "scope": str(bit1_challenge["scope"]),
        }
    body = _canonical_json(payload)
    headers = {
        "Content-Type": MEDIA_JSON,
        "Cache-Control": "no-store",
        "Repr-Digest": format_repr_digest(body),
        "Accept-Query": ACCEPT_QUERY_VALUE,
    }
    return 428, headers, body


def _parse_port_payload(body: bytes) -> list[port.Edge]:
    """Parse one or more port1 edges (raw 129-byte multiples or %port1 lines)."""
    if not body:
        raise port.Refusal("no_head")
    if body.startswith(b"%port1 "):
        try:
            text = body.decode("ascii")
        except UnicodeDecodeError as error:
            raise port.Refusal("bad_edge") from error
        edges = [port.parse_record(line + "\n") for line in text.splitlines() if line]
        if not edges:
            raise port.Refusal("no_head")
        return edges
    if len(body) % 129 != 0:
        raise port.Refusal("bad_edge")
    edges: list[port.Edge] = []
    for offset in range(0, len(body), 129):
        raw = body[offset : offset + 129]
        try:
            edges.append(port.Edge(raw[:32], raw[32:64], raw[64:96], raw[96:128], raw[128]))
        except ValueError as error:
            raise port.Refusal("bad_edge") from error
    return edges


def _refusal_status(code: str) -> int:
    if code in {"unpinned", "stale_challenge", "weak_stamp", "bad_stamp", "stamp_mismatch"}:
        return 428
    if code in {"root_mismatch", "combine_conflict", "collision", "mismatch"}:
        return 409
    return 400


def _refusal_response(code: str, status: int | None = None) -> tuple[int, dict[str, str], bytes]:
    http_status = _refusal_status(code) if status is None else status
    body = _canonical_json({"refused": code})
    headers = {
        "Content-Type": MEDIA_JSON,
        "Cache-Control": "no-store",
        "Repr-Digest": format_repr_digest(body),
    }
    return http_status, headers, body


def admit_port_message(
    body: bytes,
    headers: Mapping[str, str],
    *,
    src_levels_by_id: Mapping[bytes, bytes | np.ndarray],
    pins: Mapping[bytes, bytes],
    expected_combine: int,
    expected_iface: bytes | None = None,
    trust_cone: Collection[bytes] | None = None,
    bit1_verifier: Callable[[Mapping[str, str], bytes], str | None] | None = None,
    bit1_challenge: dict | None = None,
    on_admit: Callable[[list[port.Edge], bytes, bytes], None] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Handle an HTTP POST port1 message with 428 preconditions, Repr-Digest, and Q30 replay."""
    try:
        _reject_forbidden_headers(headers)
    except Refusal as error:
        return _refusal_response(error.code, status=400)

    if not body:
        if expected_iface is not None:
            return challenge_428(
                expected_iface,
                expected_combine,
                trust_cone_required=(expected_combine == port.COMBINE_MAX),
                bit1_challenge=bit1_challenge,
            )
        return _refusal_response("no_head", status=428)

    try:
        body_digest = verify_repr_digest(_ci_get(headers, "Repr-Digest"), body)
    except Refusal as error:
        if error.code == "bad_digest" and expected_iface is not None and _ci_get(headers, "Repr-Digest") is None:
            return challenge_428(
                expected_iface,
                expected_combine,
                trust_cone_required=(expected_combine == port.COMBINE_MAX),
                bit1_challenge=bit1_challenge,
            )
        return _refusal_response(error.code)

    if bit1_verifier is not None:
        try:
            refused_code = bit1_verifier(headers, body_digest)
        except Refusal as error:
            return _refusal_response(error.code, status=428)
        if refused_code is not None:
            return _refusal_response(refused_code, status=428)

    try:
        edges = _parse_port_payload(body)
        if expected_iface is not None and any(edge.iface != expected_iface for edge in edges):
            raise port.Refusal("root_mismatch")
        joined_head, joined_levels = port.replay_cut(
            edges,
            src_levels_by_id,
            pins,
            expected_combine=expected_combine,
            trust_cone=trust_cone,
        )
    except (port.Refusal, web.Refusal, Refusal) as error:
        return _refusal_response(error.code)

    if on_admit is not None:
        on_admit(edges, joined_head, joined_levels)

    reply = _canonical_json(
        {
            "admitted": True,
            "combine": expected_combine,
            "edges": [edge.id.hex() for edge in sorted(edges, key=lambda e: e.id)],
            "joined_head": joined_head.hex(),
            "levels_root": hashlib.sha256(joined_levels).hexdigest(),
        }
    )
    resp_headers = {
        "Content-Type": MEDIA_JSON,
        "Repr-Digest": format_repr_digest(reply),
        "Accept-Query": ACCEPT_QUERY_VALUE,
    }
    return 200, resp_headers, reply


def query_port_replay(
    body: bytes,
    headers: Mapping[str, str],
    *,
    src_levels_by_id: Mapping[bytes, bytes | np.ndarray],
    pins: Mapping[bytes, bytes],
    expected_combine: int,
    expected_iface: bytes | None = None,
    trust_cone: Collection[bytes] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Handle a safe, idempotent RFC 10008 HTTP QUERY replay probe (mutates no state)."""
    return admit_port_message(
        body,
        headers,
        src_levels_by_id=src_levels_by_id,
        pins=pins,
        expected_combine=expected_combine,
        expected_iface=expected_iface,
        trust_cone=trust_cone,
        bit1_verifier=None,
        on_admit=None,
    )


def query_world_rollout(
    body: bytes,
    headers: Mapping[str, str],
    *,
    verify_fn: Callable[[bytes], dict],
) -> tuple[int, dict[str, str], bytes]:
    """Handle a safe, idempotent RFC 10008 HTTP QUERY falsification probe for a candidate `world1` rollout."""
    try:
        _reject_forbidden_headers(headers)
        verify_repr_digest(_ci_get(headers, "Repr-Digest"), body)
        verdict = verify_fn(body)
    except (Refusal, web.Refusal, port.Refusal) as error:
        return _refusal_response(error.code)
    reply = _canonical_json({"admitted": True, "verdict": verdict})
    resp_headers = {
        "Content-Type": MEDIA_JSON,
        "Repr-Digest": format_repr_digest(reply),
        "Accept-Query": ACCEPT_QUERY_VALUE,
    }
    return 200, resp_headers, reply


def serve_declared_view(
    web_blob: bytes,
    canonical_uri: str,
    *,
    view_id: str | None = None,
    canonical_type: str = MEDIA_TMAP1,
) -> tuple[int, dict[str, str], bytes]:
    """Serve a lossy §21 declared view over HTTP 203 Non-Authoritative Information (K3)."""
    web.unpack(web_blob)
    if not canonical_uri or any(ch in canonical_uri for ch in "<>\r\n"):
        raise Refusal("bad_view")
    link = f'<{canonical_uri}>; rel="canonical"; type="{canonical_type}"'
    headers = {
        "Content-Type": MEDIA_WEB1,
        "Repr-Digest": format_repr_digest(web_blob),
        "Link": link,
        "Vary": "Accept",
    }
    if view_id is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", view_id):
            raise Refusal("bad_view")
        headers["ETag"] = f'"{view_id}"'
    return 203, headers, web_blob


def serve_world_state_view(
    tmap_blob: bytes,
    web_blob: bytes,
    canonical_uri: str,
    *,
    view_id: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Serve a lossy observation view of a canonical `world-state` tmap1 over HTTP 203 + canonical Link (K3)."""
    import tensor  # noqa: E402

    tensor.to_world_state(tmap_blob)
    return serve_declared_view(web_blob, canonical_uri, view_id=view_id, canonical_type=MEDIA_TMAP1)


def negotiate_media(
    accept: str | None,
    *,
    fits_web1: bool,
    is_declared_view: bool = False,
    exact_uri: str | None = None,
) -> tuple[int, str, dict[str, str]]:
    """Negotiate representation per RFC 9110 Accept; refuse 406 when web1 bounds are exceeded."""
    candidates: list[tuple[float, int, str]] = []
    raw = MEDIA_WEB1 if not accept else accept
    for idx, part in enumerate(raw.split(",")):
        piece = part.strip()
        if not piece:
            continue
        segments = [seg.strip() for seg in piece.split(";")]
        media = segments[0].lower()
        q = 1.0
        for param in segments[1:]:
            if param.lower().startswith("q="):
                try:
                    q = float(param[2:])
                except ValueError:
                    q = 0.0
        if q > 0.0:
            candidates.append((q, -idx, media))
    candidates.sort(reverse=True)

    for _, _, media in candidates:
        if media in (MEDIA_WEB1, MEDIA_WEB_LEGACY):
            if fits_web1:
                status = 203 if is_declared_view else 200
                return status, MEDIA_WEB1, {"Vary": "Accept"}
            headers = {"Vary": "Accept", "Content-Type": MEDIA_JSON}
            if exact_uri:
                headers["Link"] = f'<{exact_uri}>; rel="alternate"; type="{MEDIA_TMAP1}"'
            return 406, MEDIA_JSON, headers
        if media == MEDIA_TMAP1:
            return 200, MEDIA_TMAP1, {"Vary": "Accept"}
        if media == MEDIA_PNG:
            return 200, MEDIA_PNG, {"Vary": "Accept"}
        if media == "*/*":
            if fits_web1:
                return (203 if is_declared_view else 200), MEDIA_WEB1, {"Vary": "Accept"}
            return 200, MEDIA_TMAP1, {"Vary": "Accept"}

    headers = {"Vary": "Accept", "Content-Type": MEDIA_JSON}
    if exact_uri:
        headers["Link"] = f'<{exact_uri}>; rel="alternate"; type="{MEDIA_TMAP1}"'
    return 406, MEDIA_JSON, headers


def encode_svcb_candidate(payload: bytes, *, key: int = SVCB_PRIVATE_KEY_MIN) -> bytes:
    """Encode a port1 edge (129 B) or O(x) commitment (112 B) as an RFC 9460 SvcParam."""
    if not isinstance(key, int) or isinstance(key, bool) or not (SVCB_PRIVATE_KEY_MIN <= key <= SVCB_PRIVATE_KEY_MAX):
        raise ValueError("SVCB private-use SvcParamKey must be in 65280..65534")
    if len(payload) not in (112, 129):
        raise Refusal("bad_edge")
    param = key.to_bytes(2, "big") + len(payload).to_bytes(2, "big") + payload
    if len(param) >= SVCB_UDP_BUDGET:
        raise Refusal("too_large")
    return param


def decode_svcb_candidate(param: bytes) -> dict[str, object]:
    """Decode an RFC 9460 SvcParam candidate hint; never auto-enrolls into PORT_PINS."""
    if len(param) < 4:
        raise Refusal("bad_edge")
    key = int.from_bytes(param[:2], "big")
    length = int.from_bytes(param[2:4], "big")
    if not (SVCB_PRIVATE_KEY_MIN <= key <= SVCB_PRIVATE_KEY_MAX) or len(param) != 4 + length:
        raise Refusal("bad_edge")
    payload = param[4:]
    if length == 129:
        try:
            edge = port.Edge(payload[:32], payload[32:64], payload[64:96], payload[96:128], payload[128])
        except ValueError as error:
            raise Refusal("bad_edge") from error
        return {
            "key": key,
            "kind": "port1",
            "candidate_pin": edge.iface.hex(),
            "edge_id": edge.id.hex(),
            "trusted": False,
        }
    if length == 112:
        return {
            "key": key,
            "kind": "ox112",
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
            "trusted": False,
        }
    raise Refusal("bad_edge")


def verify_sample(path: str | Path) -> dict:
    """Verify the pinned port1 sample end-to-end through the §22 http428 channel."""
    edge, _, _, expected_head = port.verify_sample(path)
    sample_path = Path(path).resolve()
    pins_doc = json.loads((ROOT / "web.json").read_text(encoding="utf-8"))
    pin = next(
        item for item in pins_doc["port"]["records"] if (ROOT / item["path"]).resolve() == sample_path
    )
    source = next(item for item in pins_doc["composition"]["deep"] if item["head"] == edge.src.hex())
    source_blobs = [(ROOT / stage["path"]).read_bytes() for stage in source["stages"]]
    src_levels = port.deep.compose(source_blobs)[-1]
    stage_blob = (ROOT / pin["iface_path"]).read_bytes()

    # 1. Unconditioned write triggers 428
    status_428, hdr_428, body_428 = admit_port_message(
        b"",
        {},
        src_levels_by_id={edge.id: src_levels},
        pins={edge.iface: stage_blob},
        expected_combine=edge.combine,
        expected_iface=edge.iface,
    )
    if status_428 != 428:
        raise Refusal("mismatch")
    verify_repr_digest(hdr_428["Repr-Digest"], body_428)

    # 2. Conditioned retry with Repr-Digest replays Q30 and matches pinned joined_head
    raw_edge = edge.encode()
    req_headers = {
        "Content-Type": MEDIA_PORT1,
        "Repr-Digest": format_repr_digest(raw_edge),
    }
    status_200, hdr_200, body_200 = admit_port_message(
        raw_edge,
        req_headers,
        src_levels_by_id={edge.id: src_levels},
        pins={edge.iface: stage_blob},
        expected_combine=edge.combine,
        expected_iface=edge.iface,
    )
    if status_200 != 200:
        raise Refusal("mismatch")
    verify_repr_digest(hdr_200["Repr-Digest"], body_200)
    result = json.loads(body_200.decode("utf-8"))
    if result["joined_head"] != expected_head.hex():
        raise Refusal("bad_head")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="http_channel", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    verify = sub.add_parser("verify", help="replay a pinned port1 sample over the http428 channel")
    verify.add_argument("sample")
    args = ap.parse_args(argv)
    try:
        result = verify_sample(args.sample)
        print(f"admitted={result['admitted']} joined_head={result['joined_head']}")
    except (Refusal, port.Refusal, web.Refusal, OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
