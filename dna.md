# `.dna`

A DNA sequence is the primitive datum of the wetware stack: one ASCII string over `ACGT`, and nothing else. A `.dna` file is one such sequence written as a single FASTA record, and `sha256` of its bases is its root. Every repository that speaks about DNA — webs, oligo pools, loops, build plans, chromosome tokens and wiki pages — speaks about this one object. This page names the file form; [`docs/follow-agent-contract.md`](docs/follow-agent-contract.md) §9 and §13 define it and govern on any conflict.

```toml
[dna]
media_type = "text/vnd.dna"            # vendor tree, not registered with IANA
extension  = ".dna"                    # ".fa" is the same bytes under its FASTA name
alphabet   = "ACGT"                    # uppercase, no N, no gaps, no U, no lowercase
version    = "1.0.0"
spec       = "docs/follow-agent-contract.md"
reference  = "ref/dna.py"

[pipeline]
input   = "bases --one FASTA record { one '>' line, then the sequence }"
process = "constrain { dna1 cipher §9; pool1 oligos §10 } | view { loop1 §12 }"
output  = "sequence --fileformat .dna { root = sha256(ascii(seq)); chain root = sha256(salt || ascii(seq)) }"
```

## Axioms

The stack laws S1–S7 (contract §13) hold for this format and are not restated here.

1. **One alphabet.** A sequence is non-empty and holds only `A`, `C`, `G` and `T`. A file holds exactly one record. Anything else is refused with `bad_base` (contract §5).
2. **Root is identity.** `root = sha256(ascii(seq))` in lowercase hex. A chromosome commits its **chain root** `sha256(salt || ascii(seq))` with a random 32-byte salt instead, so the chain does not leak a short sequence (contract §9); Bases calls it `root` and helix `sequence-root`. The two roots are never compared: only a salt holder can link them.
3. **Fixed once committed.** A sequence that has been committed on chain is never rewritten; a changed sequence is a new sequence with a new root ([`docs/organize-stack.md`](docs/organize-stack.md), `wetwareorg/bases`).
