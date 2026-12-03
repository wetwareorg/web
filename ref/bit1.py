"""Reference implementation of bit/1 Hashcash edge stamps."""

from __future__ import annotations

import re
from collections.abc import MutableSet, Set
from typing import Callable

from blake3 import blake3

Hash = Callable[[bytes], bytes]
SCOPE_RE = re.compile(r"^[a-z0-9_.:/-]{1,64}$")
STAMP_FIELDS = {"scope", "payload", "challenge", "counter", "bits"}


def b3(data: bytes) -> bytes:
    return blake3(data).digest()


def lp(data: bytes) -> bytes:
    if len(data) > 0xFFFFFFFF:
        raise ValueError("length exceeds u32")
    return len(data).to_bytes(4, "big") + data


def work(scope: str, payload: bytes, challenge: bytes, counter: int, digest: Hash = b3) -> bytes:
    if not SCOPE_RE.fullmatch(scope):
        raise ValueError("invalid scope")
    if len(payload) != 32 or len(challenge) != 32:
        raise ValueError("payload and challenge must be 32 bytes")
    if isinstance(counter, bool) or not 0 <= counter <= 0xFFFFFFFFFFFFFFFF:
        raise ValueError("counter is outside u64")
    result = digest(
        b"bit/1\0"
        + lp(scope.encode("utf-8"))
        + payload
        + challenge
        + counter.to_bytes(8, "big")
    )
    if len(result) != 32:
        raise ValueError("hash function must return 32 bytes")
    return result


def leading_zero_bits(value: bytes) -> int:
    count = 0
    for byte in value:
        if byte == 0:
            count += 8
            continue
        count += 8 - byte.bit_length()
        break
    return count


def _shape(stamp: object) -> bool:
    if not isinstance(stamp, dict) or set(stamp) != STAMP_FIELDS:
        return False
    if not isinstance(stamp["scope"], str) or not SCOPE_RE.fullmatch(stamp["scope"]):
        return False
    if any(
        not isinstance(stamp[name], str)
        or not re.fullmatch(r"[0-9a-f]{64}", stamp[name])
        for name in ("payload", "challenge")
    ):
        return False
    if any(isinstance(stamp[name], bool) or not isinstance(stamp[name], int) for name in ("counter", "bits")):
        return False
    return 0 <= stamp["counter"] <= 0xFFFFFFFFFFFFFFFF and 0 <= stamp["bits"] <= 255


def verify(
    stamp: object,
    minimum: int,
    known_challenges: Set[bytes],
    used_challenges: MutableSet[bytes],
    digest: Hash = b3,
    *,
    expected_scope: str | None = None,
    expected_payload: bytes | None = None,
) -> str | None:
    if not _shape(stamp):
        return "bad_stamp"
    assert isinstance(stamp, dict)
    if isinstance(minimum, bool) or not 0 <= minimum <= 255:
        raise ValueError("minimum must be a u8")
    if stamp["bits"] < minimum:
        return "weak_stamp"
    payload = bytes.fromhex(stamp["payload"])
    challenge = bytes.fromhex(stamp["challenge"])
    if expected_scope is not None and stamp["scope"] != expected_scope:
        return "stamp_mismatch"
    if expected_payload is not None and payload != expected_payload:
        return "stamp_mismatch"
    if challenge not in known_challenges or challenge in used_challenges:
        return "stale_challenge"
    if leading_zero_bits(
        work(stamp["scope"], payload, challenge, stamp["counter"], digest)
    ) < stamp["bits"]:
        return "stamp_mismatch"
    used_challenges.add(challenge)
    return None


def mint(
    scope: str,
    payload: bytes,
    challenge: bytes,
    bits: int,
    digest: Hash = b3,
) -> dict[str, str | int]:
    if isinstance(bits, bool) or not 0 <= bits <= 255:
        raise ValueError("bits must be a u8")
    if not SCOPE_RE.fullmatch(scope):
        raise ValueError("invalid scope")
    if not isinstance(payload, bytes) or len(payload) != 32 or not isinstance(challenge, bytes) or len(challenge) != 32:
        raise ValueError("payload and challenge must be 32 bytes")
    if digest is b3:
        prefix = blake3(b"bit/1\0" + lp(scope.encode("utf-8")) + payload + challenge)
        for counter in range(0x10000000000000000):
            h = prefix.copy()
            h.update(counter.to_bytes(8, "big"))
            if leading_zero_bits(h.digest()) >= bits:
                return {
                    "scope": scope,
                    "payload": payload.hex(),
                    "challenge": challenge.hex(),
                    "counter": counter,
                    "bits": bits,
                }
        raise OverflowError("no u64 counter satisfies the requested work")
    for counter in range(0x10000000000000000):
        if leading_zero_bits(work(scope, payload, challenge, counter, digest)) >= bits:
            return {
                "scope": scope,
                "payload": payload.hex(),
                "challenge": challenge.hex(),
                "counter": counter,
                "bits": bits,
            }
    raise OverflowError("no u64 counter satisfies the requested work")
