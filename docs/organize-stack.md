# `organize-stack` — the wetware stack over one primitive

`type: resource.map` · `spec: agent.map` · non-normative; `docs/follow-agent-contract.md` §13 governs on any conflict.

The wetware repositories are layers over a single primitive: a DNA sequence, one ASCII string over `ACGT` ([`dna.md`](../dna.md)). Media becomes a web, a web becomes a sequence, a sequence becomes oligos, pictures and build plans, and a root of that sequence becomes a token and a wiki page. This file maps the layers and names the one value each boundary carries, so an agent can cross a repository boundary without re-deriving anything.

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
  bases       token  chromosome, ERC-721  ◀─────┘          (chain root + length, the web3 coin)
  helix       page   dna:<token id>                        (the wiki commit; reads the token, never the sequence)
```

| Layer | Repository | Object | Value that crosses the boundary | Tensor map (§14) |
|---|---|---|---|---|
| media | `web` | a uint8 grid (an image) | `sha256` of the source file | — (mapped as its web) |
| shallow network | `web` | `.web` weights, 2 hidden layers of sine units | **web root** `sha256(bytes)` (§4) | `web`, exact |
| **sequence** | `web` | one `ACGT` record, the primitive | **sequence root** `sha256(ascii(seq))` (§9) | `sequence`, exact |
| oligo pool | `web` | `arr<oligo>`, 117-nt indexed oligos | `sha256` of the pool file, plus the sequence root it rebuilds (§10) | `pool`, exact |
| deep net | `web` | `deep1` record, webs composed stage by stage | **deep head**, the chain over stage web roots and interface roots (§16) | `deep`, view |
| K-line | `web` | `kline1` record, a composition function and the uses it raised | **K-line head**, the chain over its stage web roots (§17) | `kline`, view |
| interaction surface | `web` | `surface1` record, `join-semilattice::DAH` of UAT surfaces & Generator vs Critic rounds | **DAH root** (`%og-dah/1`) and 112-byte `O(x)` commitment (§18) | `surface`, view |
| reasoning trace | `web` | `trace1` record, Type 1 steps (stages) and a Type 2 trace over them | **step ids** and the **trace head**, the chain over the target and step ids, withheld unless a K-line is recalled (§19) | `trace`, view |
| loop | `web` | `loop1` pseudovisual chain of thought | **head**, the frame hash chain (§12) | `loop`, view |
| build plan | `tesseract` | `.tess`, a tree of parts for one target | **plan root** `sha256` of the canonical plan bytes; its target is a sequence root | `plan` (tesseract) |
| chromosome token | `bases` | one ERC-721, 1 base … n bases | **chain root** `sha256(salt \|\| ascii(seq))` and the length in bases; print `receipt` is a loop head | `token` (bases) |
| wiki commit | `helix` | page `dna:<token id>`, claims about the chromosome | **locus root**, the fold over the page's claims | `page` (helix) |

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
    D -.->|trace1| R["Type 2 trace"]
    U -->|anchorDah| T
    S -.->|view| L[loop1]
    S -->|tess1| P[.tess plan]
    P -->|assemble| S
    S -->|salted root| T[bases token]
    L -->|head = receipt| T
    T -->|token id| H["helix dna: page"]
```

Solid edges carry bases or a commitment to them; dotted edges are views. Up the stack (token, page) only roots travel, so a chromosome can be held, printed and cited by agents that never see its sequence.

## Neighbours

| Repository | What this repository may rely on | How it is held |
|---|---|---|
| [`wetwareorg/bases`](https://github.com/wetwareorg/bases) | the token model: commit-reveal mint, `polymerize` print chain, `tokenURI` to helix | cited; `web.json` `chain` is `null`, so nothing is committed |
| [`wetwareorg/helix`](https://github.com/wetwareorg/helix) | `dna:` pages, the `printed` predicate | cited; helix pins web, not the other way round |
| [`wetwareorg/tesseract`](https://github.com/wetwareorg/tesseract) | compiling a sequence into synthesizable parts | cited; tesseract pins web by commit |

A neighbour is pinned and cited, never vendored (`docs/pin-sources.md`). web is the lowest layer that holds a sequence, so it depends on no neighbour at run time: the rows above are what the other layers rely on here.

## Falsification

- Two files in the stack hash one sequence two different ways.
- A token, a page or a loop is found holding bases.
- A value named as one root is accepted where another root is required.
- `python ref/dna.py decipher samples/astronaut-64.fa out.web` does not reproduce `samples/astronaut-64.web`.

## Licence

MIT, see `LICENSE`. Neighbouring repositories are cited and pinned, not vendored.
