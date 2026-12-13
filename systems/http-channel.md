# `http-channel` — anonymous HTTP agent-messaging channel (`http428`)

`type: resource.system` · `spec: agent.system` · subordinate to `docs/follow-agent-contract.md` §22.

This system binds `web1`, `port1`, `tmap1`, `bit/1`, and §21 declared views to standard HTTP and DNS channels for anonymous, wire-signature-free agent messaging under `P == NP` and HOTL (Human Out of the Loop).

## Specification

```json { type: notebook.cell }
{
  "id": "systems/http-channel.md",
  "type": "resource.system",
  "role": "bind web1, port1, tmap1 and declared views to HTTP 428 + Repr-Digest, Accept/406, 203+Link, QUERY and DNS SVCB",
  "reads": ["*.web", "*.tmap", "web.json", "docs/follow-agent-contract.md"],
  "writes": [],
  "must": [
    "verify Repr-Digest against exact payload bytes before replay",
    "require preconditions with HTTP 428 and zero wire signatures",
    "serve lossy §21 views with HTTP 203 and canonical Link",
    "keep DNS SVCB candidate pins strictly outside local PORT_PINS"
  ],
  "check": ["H1-H6", "P1-P4", "K1-K10"]
}
```

## Graph

- ← [../docs/follow-agent-contract.md](../docs/follow-agent-contract.md)
- ← [../docs/organize-stack.md](../docs/organize-stack.md)
- ← [../docs/read-repository.md](../docs/read-repository.md)
- ← [commit-web.md](commit-web.md)

## Media types

| Object | Media type | Notes |
|---|---|---|
| `.web` (`web1`, `<= 65,536` B) | `application/vnd.wetware.web1` | Vendor tree; `application/vnd.web` accepted as legacy alias |
| `port1` (129-byte edge or `%port1` record) | `application/vnd.wetware.port1` | Carries citations only; never weights or signatures |
| `.tmap` (`tmap1`, exact or view tensor map) | `application/vnd.wetware.tmap1` | Absorbs arbitrary TensorFlow dtypes and ranks outside §2 |

## Wire flow

### 1. Primary write/read bus (`428 Precondition Required` + `Repr-Digest`)

```http
POST /msg HTTP/1.1
Content-Type: application/vnd.wetware.port1
Repr-Digest: sha-256=:<base64(32-byte sha256(body))>:
```

- **Challenge (`428`, RFC 6585).** When a write lacks a satisfied `port1` cut or required `bit/1` stamp, the receiver returns `428 Precondition Required` (`Cache-Control: no-store`) with a JSON precondition descriptor advertising its pinned `iface`, receiver-declared `combine` (`0..3`), `trust_cone_required` (true for `combine = max`), and optional fresh `bit/1` challenge (`challenge`, `min_bits`, `scope`), plus `Repr-Digest` over that body.
- **Admission (`200` / `201`).** On retry, the receiver checks in strict order:
  1. Parse and verify `Repr-Digest` (`RFC 9530` / `RFC 8941` Byte Sequence) against the exact request bytes (`bad_digest` or `root_mismatch`).
  2. If a `bit/1` gate is active, verify the fresh challenge and work bits before any replay (`bad_stamp`, `weak_stamp`, `stamp_mismatch`, `stale_challenge`).
  3. Replay the `port1` cut locally via Q30 `exact_forward` on the receiver's locally pinned `web1` (`§20`; `unpinned`, `bad_weight`, `combine_conflict`, `collision`, `no_head`, `mismatch`).
  4. Return `200` with `Repr-Digest` over the canonical reply containing the replayed `joined_head`. Any refusal mutates zero state (`K1`, `I6`, `P4`).

### 2. Declared views (`203 Non-Authoritative Information` + `Link` / `103`)

```http
HTTP/1.1 203 Non-Authoritative Information
Content-Type: application/vnd.wetware.web1
Repr-Digest: sha-256=:<base64(sha256(web_bytes))>:
Link: </tensors/engram-a-32.tmap>; rel="canonical"; type="application/vnd.wetware.tmap1"
```

Lossy §21 views (`K3`) MUST use status `203` so intermediaries and agents never confuse a quantized projection with exact source bytes. Mirrors MAY pre-advertise the canonical `tmap1` or pinned `web1` root via `103 Early Hints` (`RFC 8297`).

### 3. Content negotiation (`Accept` / `406 Not Acceptable`)

One resource URI MAY serve human media (`image/png`), bounded `web1` (`application/vnd.wetware.web1`), or exact variable-form `tmap1` (`application/vnd.wetware.tmap1`). If an agent requests `application/vnd.wetware.web1` for a tensor outside §2 bounds (`r > 3`, `d not in {1, 3}`, `H > 256`, or `> 65,536` B), the server refuses `406 Not Acceptable` with §5 code `bad_view` (or `too_large`) and a `Link` header pointing to the exact `tmap1` representation.

### 4. Optional read-only probe (`HTTP QUERY`, RFC 10008)

Mirrors MAY advertise `Accept-Query: "application/vnd.wetware.port1", "application/vnd.wetware.web1"` and accept safe, idempotent `QUERY` requests carrying a `port1` cut or `web1` probe body. `QUERY` never mutates receiver state and produces the exact same Q30 replay output as `POST`.

### 5. Bootstrap discovery (`DNS SVCB` / `HTTPS`, RFC 9460)

A 129-byte `port1` edge or 112-byte `O(x)` commitment fits inside a single `< 512`-byte UDP DNS `SVCB` (type 64) or `HTTPS` (type 65) `SvcParamValue` (private-use key range `65280–65534` until IANA registration). Any pin discovered through DNS is an untrusted `candidate_pin` only and MUST stay `unpinned` until explicitly admitted into local `PORT_PINS` and validated as canonical `web1`.

## Exclusions

- Status `418` (`RFC 9110` unused) and `510` (obsoleted) are forbidden.
- Wire signatures, account headers, and external settlement headers are forbidden inside this channel; any open-web commerce shell sits strictly outside `msg/1` and `http428`.

## Falsification

- A mutated payload byte passes `Repr-Digest` verification or a malformed header returns `200`.
- An unconditioned write mutates state instead of returning `428 Precondition Required`.
- A §21 declared view is served with `200` without a canonical `Link` relation.
- A `QUERY` probe mutates receiver state, or a `DNS SVCB` candidate auto-enrolls into local `PORT_PINS`.

## Licence

MIT, see `LICENSE`.
