# `.dna`

A DNA sequence is the primitive datum of the wetware stack: one ASCII string over `ACGT`, and nothing else. A `.dna` file is one such sequence written as a single FASTA record, and `sha256` of its bases is its root. Every repository that speaks about DNA — webs, oligo pools, loops, build plans, content-addressed receipts and wiki pages — speaks about this one object. This page names the file form; [`docs/follow-agent-contract.md`](docs/follow-agent-contract.md) §9 and §13 define it and govern on any conflict.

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
output  = "sequence --fileformat .dna { root = sha256(ascii(seq)) }"
```

## Axioms

1. **One alphabet.** A DNA sequence is one non-empty FASTA record over `ACGT` (contract §9).
2. **Root is identity.** `sha256(ascii(seq))` identifies content only and grants no rights (contract §13).
3. **Fixed once pinned.** A pinned sequence is immutable; a change gets a new root (contract §13).
