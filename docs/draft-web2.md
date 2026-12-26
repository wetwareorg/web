# Draft: `web2`

**Status: draft; non-normative.** The `web1` contract remains authoritative: every `web1` file remains valid `web1`, is never rewritten, and keeps its `web1:<root>` identity forever (K4).

## Goal

`web2` generalizes `web1` across input feature width (`d_in`), activation, weight dtype, and depth so transition kernels can consume multi-channel `(patch, coords, state, action, context)` inputs (`d_in > r`) while preserving exact Q30 integer replay (`P == NP`, K5).

## Header

All integers are unsigned little-endian. `d_in` is the input feature width (`W1: d_in × H`), decoupled from spatial output grid rank `r`. `H` is the shared hidden width, `d` the output channel count, and `L` the hidden-layer count.

| Offset | Size | Field | Draft value |
|---|---:|---|---|
| 0 | 4 | magic | ASCII `web2` |
| 4 | 1 | activation | `1` = sine (`web1`); `2` = `relu1`, `clamp(z, 0, 1)` |
| 5 | 1 | dtype | `1` = binary16 (`web1`); `2` = bfloat16; `3` = binary32; `4` = int8 with one binary16 scale per tensor (`w = q·s`) |
| 6 | 1 | `L` | 1–8 hidden layers (`web1` has `L = 2`) |
| 7 | 2 | `d_in` | 1–256 input feature channels (decoupled from spatial rank `r`) |
| 9 | 2 | `H` | 1–256 shared units in every hidden layer |
| 11 | 2 | `omega0` | 1–255; scales only the first layer for sine, and must be 1 for `relu1` |
| 13 | 1 | `r` | 1–3 spatial output grid rank |
| 14 | 2·r | grid | each axis ≥ 2 |
| 14+2r | 1 | `d` | 1–16 output channels (1–4 for rendered media grids; up to 16 for latent transition kernels) |
| 15+2r | dtype-dependent | weights | canonical values in the order below |

The maximum file size is 65,536 bytes. The `web1` canonical-form rule and closed-list refusal codes (`bad_magic`, `bad_header`, `bad_weight`, `too_large`, `truncated`, `trailing_bytes`) apply (K1).

## Weights

Store `W1, b1`, then `(Wk, bk)` for `k = 2..L`, then `Wout, bout`, each tensor row-major. Shapes are `W1: d_in × H`, `b1: H`, `Wk: H × H`, `bk: H`, `Wout: H × d`, and `bout: d`.

`P = d_in·H + L·H + (L − 1)·H² + H·d + d` is the number of scalar weights and biases. For `int8`, each tensor also stores one binary16 scale `s`, with `w = q·s`.

## Exact Q30 Decode & `< 2^63` Overflow Bounds

Generalize the `web1` §3 Q30 scheme layer by layer (`EXACT_Q = 30`, `WEIGHT_Q = 24`):

- Every input feature `x_j` is a Q30 signed integer with `|x_j| ≤ 2^30`.
- Every weight `w` is converted to `round_half_even(w · 2^24)` with `|w| < 2^15` (else refuse `bad_weight`), so `|w_q| < 2^39`.
- Each matmul splits `w_q = (hi << 24) | lo` with `|hi| < 2^15` and `0 ≤ lo < 2^24`:
  - `hi` accumulation over `K ≤ max(d_in, H) = 256` terms: `|∑ x_j · hi_j| ≤ 256 · 2^30 · 2^15 = 2^53 << 2^63`.
  - `lo` accumulation over `K ≤ 256` terms: `|∑ x_j · lo_j| ≤ 256 · 2^30 · 2^24 = 2^62 < 2^63` (with `+ 2^23` rounding bias still strictly `< 2^63`).
- Activation 1 (`sine`) returns Q30 values in `[-2^30, 2^30]`; activation 2 (`relu1`) computes `min(max(0, z), 2^30)` in Q30. Both keep every hidden activation bounded by `|h_j| ≤ 2^30`, so the `< 2^63` bound holds identically at every layer `1..L` and the output layer.

## Equivalence

A sine, binary16, `L = 2`, `d_in = r` `web2` with the same weights as a `web1` decodes to the same `exact_decode` levels. The header bytes and roots differ, so every `web1` remains cited as `web1:<root>` forever (K4).

## Graph

- ← [follow-agent-contract.md](follow-agent-contract.md)
