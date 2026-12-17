# `organize-stack` — the wetware stack over one primitive

`type: resource.map` · `spec: agent.map` · non-normative; `docs/follow-agent-contract.md` §13 governs on any conflict.

The wetware repositories are layers over a single primitive: a DNA sequence, one ASCII string over `ACGT` ([`dna.md`](../dna.md)). Media becomes a web, a web becomes a sequence, and sequence roots flow into oligos, pictures, build plans, content-addressed receipts and wiki pages. This file maps the layers and names the one value each boundary carries.

## Specification

```json { type: notebook.cell }
{
  "id": "docs/organize-stack.md",
  "type": "resource.map",
  "role": "place each repository in the stack and name the value crossing each boundary",
  "reads": ["dna.md", "web.json", "docs/follow-agent-contract.md"],
  "writes": [],
  "must": ["one primitive", "one root rule per object", "no layer stores another layer's object", "pin a neighbour, never vendor it"],
  "check": ["S1-S7"]
}
```

## Graph

- ← [follow-agent-contract.md](follow-agent-contract.md)
- → [pin-sources.md](pin-sources.md)
- → [recall-klines.md](recall-klines.md)
- → [../systems/commit-web.md](../systems/commit-web.md)
- → [../systems/http-channel.md](../systems/http-channel.md)

## Hierarchy

```text { type: notebook.cell }
wetwareorg
  tesseract   .tess  build plan        parts  ──┐          (compiles a sequence into synthesizable parts)
  web         .web   shallow network     │      │
              deep1  deep net, composed  │      │          deep1 §16
              kline1 K-line, recalled    │      │          kline1 §17
              surface1 UAT DAH surface   │      │          surface1 §18 (%og-dah/1, O(x))
              trace1 Type 1/2 reasoning  │      │          trace1 §19 (steps, K-line gated head)
              .dna   sequence  ◀─────────┘      │          (the primitive; this repository defines it)
                     oligos  arr<oligo>         │          pool1 §10
                     loop                       │          loop1 §12
  catalog     git/1  receipt                              (content-addressed graph root)
              bit/1  edge stamp                            (work over a fresh challenge)
              port/1 flat edge                             (129-byte citation replayed on pinned .web)
  helix       msg/1  reactor network                       (open-web want/have/same/append, HOTL: Human Out of the Loop)
              page   dna:<sequence root>                   (indexes the same content identity)
  verifier    receipt  verdict receipt  (deterministic CPU check of an artifact root against pinned laws)
```

| Layer | Repository | Object | Value that crosses the boundary | Tensor map (§14) |
|---|---|---|---|---|
| media | `web` | a uint8 grid (an image) | `sha256` of the source file | — (mapped as its web) |
| shallow network | `web` | `.web` weights, 2 hidden layers of sine units (`<= 65,536 B`) | **web root** `sha256(bytes)` (§4, cache key for Q30 `exact_forward` replay) | `web`, exact |
| **sequence** | `web` | one `ACGT` record, the primitive | **sequence root** `sha256(ascii(seq))` (§9) | `sequence`, exact |
| oligo pool | `web` | `arr<oligo>`, 117-nt indexed oligos | `sha256` of the pool file, plus the sequence root it rebuilds (§10) | `pool`, exact |
| deep net | `web` | `deep1` record, trajectory over shallow `web1` nodes | **deep head**, the chain over stage web roots and interface roots (§16) | `deep`, view |
| K-line | `web` | `kline1` record, a composition function and the uses it raised | **K-line head**, the chain over its stage web roots (§17) | `kline`, view |
| interaction surface | `web` | `surface1` record, `join-semilattice::DAH` of UAT surfaces & Generator vs Critic rounds | **DAH root** (`%og-dah/1`) and 112-byte `O(x)` commitment (§18) | `surface`, view |
| reasoning trace | `web` | `trace1` record, Type 1 steps (stages) and a Type 2 trace over them | **step ids** and the **trace head**, the chain over the target and step ids, withheld unless a K-line is recalled (§19) | `trace`, view |
| port edge | `web` / `catalog` | `port1` 129-byte flat edge citing a receiver-pinned `web1` | **edge id** and **joined head** replayed via Q30 `exact_forward` (§20; zero weights or signatures on wire) | `port`, view |
| HTTP channel | `web` | `http428` binding (`428` + `Repr-Digest`, `Accept`/`406`, `203`+`Link`, `QUERY`, `DNS SVCB`) | **Repr-Digest** (`sha-256` byte sequence) & replayed `port1` **joined head** (§22; anonymous, zero wire signatures) | — (transport over `web1`/`port1`/`tmap1`) |
| loop | `web` | `loop1` pseudovisual chain of thought | **head**, the frame hash chain (§12) | `loop`, view |
| build plan | `tesseract` | `.tess`, a tree of parts for one target | **plan root** `sha256` of the canonical plan bytes; its target is a sequence root | `plan` (tesseract) |
| git/1 receipt | `catalog` | a Merkle-CRDT graph | **git/1 root**, the content-addressed graph head | `git/1` |
| bit/1 edge stamp | `catalog` | Hashcash over a graph delta | **bit/1 stamp**, outside the graph root | `bit/1` |
| wiki page | `helix` | page `dna:<sequence root>`, claims about content | **locus root**, the fold over the page's claims (`msg/1` reactor wire) | `page` (helix) |
| verdict receipt | `verifier` | a `verified`/`refuted`/refusal result over an artifact root and a pinned law set | **receipt digest** `sha256` of the canonical receipt, and **binding digest** over held artifact root, pinned law sha and receipt digest | — |

Reading the column: each row's object is named by exactly one value, and that value is what a neighbouring repository stores, pins or commits. A layer that needs a neighbour's object fetches it by that value and checks it; it never recomputes it a second way and never renames it.

## Rules

The rules S1–S7 are `docs/follow-agent-contract.md` §13 and are stated only there: one primitive, one root rule, no crossed names, bases stay in sequence files, two-way or a view, refuse never guess, one tensor map.

## Direction

```mermaid { type: notebook.cell }
flowchart LR
    M[media] -->|encode| W[.web]
    W -->|dna1| S[sequence]
    S -->|dna1| W
    S -->|pool1| O["arr&lt;oligo&gt;"]
    O -->|unpool| S
    W -->|deep1| D[deep net]
    W -->|surface1| U["DAH surface / O(x)"]
    D -.->|trace1| T["Type 2 trace"]
    S -.->|view| L[loop1]
    S -->|tess1| P[.tess plan]
    P -->|assemble| S
    S -->|sequence root| R[git/1 receipt]
    R -->|bit/1 stamp| B[edge work]
    S -->|sequence root| H["helix dna: page"]
```

Solid edges carry bases or content roots; dotted edges are views. Across repository boundaries, consumers verify the root and never infer authority from it.

## Neighbours

| Repository | What this repository may rely on | How it is held |
|---|---|---|
| [`wetwareorg/bases`](https://github.com/wetwareorg/bases) | sequence content roots | cited; it consumes the root without changing its meaning |
| [`wetwareorg/med3`](https://github.com/wetwareorg/med3) | sequence content roots | cited; the root remains a content identifier |
| [`wetwareorg/helix`](https://github.com/wetwareorg/helix) | `dna:` pages keyed by sequence root | cited; helix consumes the root |
| [`wetwareorg/verifier`](https://github.com/wetwareorg/verifier) | deterministic verdict receipts over artifact roots | cited; verifier holds roots, never bases or weights |
| [`wetwareorg/tesseract`](https://github.com/wetwareorg/tesseract) | compiling a sequence into synthesizable parts | cited; tesseract pins web by commit |

A neighbour is pinned and cited, never vendored (`docs/pin-sources.md`). web is the lowest layer that holds a sequence, so it depends on no neighbour at run time: the rows above are what the other layers rely on here.

## Falsification

- Two files in the stack hash one sequence two different ways.
- A receipt, a page or a loop is found holding bases.
- A value named as one root is accepted where another root is required.
- `python ref/dna.py decipher samples/astronaut-64.fa out.web` does not reproduce `samples/astronaut-64.web`.

## Licence

MIT, see `LICENSE`. Neighbouring repositories are cited and pinned, not vendored.
