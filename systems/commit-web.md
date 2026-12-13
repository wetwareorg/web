# `commit-web` — content-addressed web receipts

`type: resource.system` · `spec: agent.system` · subordinate to `docs/follow-agent-contract.md`.

This system identifies web bytes and surface transitions by their content roots. A web root is SHA-256 of its exact bytes; a `git/1` receipt commits a graph of versioned transitions; `bit/1` stamps work over a delta without changing the graph core.

## Specification

```json { type: notebook.cell }
{
  "id": "systems/commit-web.md",
  "type": "resource.system",
  "role": "verify content-addressed web bytes and surface receipts",
  "reads": ["*.web", "web.json"],
  "writes": ["local git/1 receipts"],
  "must": ["check each root against its bytes", "replay every transition", "check bit/1 stamps before graph verification"],
  "check": ["W3", "W6", "I1-I8"]
}
```

## Graph

- ← [../skills/decode-web.md](../skills/decode-web.md)
- ← [../docs/follow-agent-contract.md](../docs/follow-agent-contract.md)
- ← [../docs/organize-stack.md](../docs/organize-stack.md)
- → [http-channel.md](http-channel.md)

## Algorithm

```text { type: notebook.cell }
web_root(web) := sha256(web)
receipt(G) := git/1 root of the canonical Merkle-CRDT graph
step(G, Δ) := the canonical 108-byte git/1 commitment
stamp(Δ, challenge) := bit/1(scope, git/1 root(Δ), fresh_random_32_bytes, work)

read(root):
  bytes := fetch content by root
  if sha256(bytes) != root: fail(root_mismatch)
  return bytes

admit(G, Δ, stamp):
  check fresh challenge and bit/1 work before replay
  validate each (vid, rank) reference and graph invariant
  return G ⊔ Δ
```

- The canonical graph and stamp bytes and refusal codes are defined by [`catalog/systems/git-1.md`](https://github.com/wetwareorg/catalog/blob/main/systems/git-1.md) and [`catalog/systems/bit-1.md`](https://github.com/wetwareorg/catalog/blob/main/systems/bit-1.md).
- Web-specific port replay uses receiver-pinned `.web` bytes as defined by [`catalog/systems/port-1.md`](https://github.com/wetwareorg/catalog/blob/main/systems/port-1.md) and contract §20.
- The legacy `%og-dah/1` surface format remains unchanged; new surface receipts use the versioned `git/1` mode.

## Falsification

- A fetched web's bytes do not hash to the requested root.
- A graph delta fails a catalog invariant or its step does not replay.
- A stamp is malformed, weak, mismatched, or uses a stale challenge.

## Licence

MIT, see `LICENSE`.
