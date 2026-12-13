# Draft: `web2`

**Status: draft; non-normative.** This proposal has no reference implementation or pinned files. The web1 contract remains authoritative.

## Goal

web2 generalizes web1 across activation, weight dtype, and depth. Every web1 file remains valid web1 and is never rewritten.

## Header

All integers are unsigned little-endian. `r` is grid rank, `H` the shared hidden width, `d` the output channel count, and `L` the hidden-layer count.

| Offset | Size | Field | Draft value |
|---|---:|---|---|
| 0 | 4 | magic | ASCII `web2` |
| 4 | 1 | activation | `1` = sine (web1); `2` = `relu1`, `clamp(z, 0, 1)` |
| 5 | 1 | dtype | `1` = binary16 (web1); `2` = bfloat16; `3` = binary32; `4` = int8 with one binary16 scale per tensor (`w = q·s`) |
| 6 | 1 | `L` | 1–8 hidden layers; web1 has `L = 2` |
| 7 | 2 | `H` | 1–256 shared units in every hidden layer |
| 9 | 2 | `omega0` | 1–255; scales only the first layer for sine, and must be 1 for `relu1` |
| 11 | 1 | `r` | 1–3 |
| 12 | 2·r | grid | each axis ≥ 2 |
| 12+2r | 1 | `d` | 1–4 |
| 13+2r | dtype-dependent | weights | canonical values in the order below |

The maximum file size is 65,536 bytes. The web1 canonical-form rule and refusal codes apply.

## Weights

Store `W1, b1`, then `(Wk, bk)` for `k = 2..L`, then `Wout, bout`, each tensor row-major. Shapes are `W1: r×H`, `b1: H`, `Wk: H×H`, `bk: H`, `Wout: H×d`, and `bout: d`.

`P = rH + LH + (L−1)H² + Hd + d` is the number of scalar weights and biases. For int8, each tensor also has one binary16 scale `s`, with each value `w = q·s`.

## Exact decode

Generalize the web1 §3 Q30 scheme layer by layer. Convert a weight to the integer `round_half_even(w·2^24)` and refuse `bad_weight` when `|w| ≥ 2^15`; binary16 `w·2^24` and int8 `q·s·2^24` are already exact integers. Activation 2, `relu1`, computes `clamp(z, 0, 1)` as `min(max(0,z), 2^30)` in Q30.

This clamp keeps every hidden-layer activation in `[0, 2^30]`, so the bound holds at every layer. With `H ≤ 256`, Q30 activations multiplied by weights below `2^40` are split at bit 24 and summed over at most 256 terms, keeping each exact accumulation below `2^63`.

## Equivalence

A sine, binary16, `L = 2` web2 with the same weights as a web1 has the same `exact_decode` levels. The bytes and roots differ, so a web1 remains cited as `web1:<root>` forever.

## Open questions

- Should hidden widths vary by layer?
- Should `omega0` be configurable per layer?
- May ReLU webs be deep1 stages?
- What reference code, pins, and predicates are required before this draft becomes a contract section?

## Graph

- ← [follow-agent-contract.md](follow-agent-contract.md)
