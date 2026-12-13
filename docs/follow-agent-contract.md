# `follow-agent-contract` — the web contract

`type: resource.contract` · `spec: agent.contract` · normative. Every other file is subordinate to this one.

A **web** is static media stored as the weights of a shallow neural network: two hidden layers of sine units map a position on a bounded grid to its channel values. By the universal approximation theorem such a network can approximate a continuous signal on that grid as closely as wanted, given enough units. The weights are the stored object; the media is regenerated from them on demand.

## Specification

```json { type: notebook.cell }
{
  "id": "docs/follow-agent-contract.md",
  "type": "resource.contract",
  "role": "define the web object, its bytes, the decoder, its root, refusals and predicates",
  "reads": ["DISCLAIMER", "web.json", "ooc/web.og"],
  "writes": [],
  "must": ["one canonical byte form", "decode is the only normative direction", "never rewrite a committed web", "match codes, not prose"],
  "check": ["W1-W8", "D1-D4", "D6-D11", "D14-D16", "S1-S7", "T1-T4", "U1-U5", "C1-C5", "L1-L6", "I1-I8", "Y1-Y6", "P1-P4", "V1-V4", "H1-H6"]
}
```

## Graph

- ← [read-repository.md](read-repository.md)
- ← [recall-klines.md](recall-klines.md)
- → [pin-sources.md](pin-sources.md)
- → [organize-stack.md](organize-stack.md)
- → [vary-cybernetics.md](vary-cybernetics.md)
- → [../skills/encode-media.md](../skills/encode-media.md)
- → [../skills/decode-web.md](../skills/decode-web.md)
- → [../skills/project-view.md](../skills/project-view.md)
- → [../systems/commit-web.md](../systems/commit-web.md)
- → [../systems/http-channel.md](../systems/http-channel.md)
- → [draft-web2.md](draft-web2.md)

## Composition

```toml { type: notebook.cell }
format = "web.md"              # the .web file format: extension, media type, magic
primitive = "dna.md"           # the .dna sequence form: the stack primitive, §13
store = "*.web"                # canonical bytes, §2
pins = "web.json"              # sample roots and fidelity
index = "ooc/web.og"           # ObjectGraph traversal index
ref = "ref/web.py"             # reference decoder (normative) and encoder (one valid fit)
dna = "ref/dna.py"             # dna1 cipher §9, pool1 oligos §10; both directions normative
loop = "ref/loop.py"           # loop1 pseudovisual chain of thought §12; replay is normative
commit = "systems/commit-web.md"
channel = "systems/http-channel.md"  # anonymous HTTP agent-messaging channel (http428), §22
stack = "docs/organize-stack.md"  # where each repository sits over the primitive, §13
tensor = "tensor.md"           # the .tmap tensor map: every layer's object as named tensors, §14
tensors = "ref/tensor.py"      # tmap1 maps §14; TensorFlow DataType codes; exact maps invert
tune = "ref/tune.py"            # weight manipulation §15: training steps, state and adapter maps, LR rules
deep = "ref/deep.py"            # deep1 composition §16: shallow webs into a deep net, interfaces hash-chained
compose = "ref/compose.py"      # kline1 §17: composition functions recalled as K-lines, deep nets grown by induction
port = "ref/port.py"            # port1 flat edges §20: receiver-pinned Q30 exact_forward replay
project = "ref/project.py"      # declared views §21: numeric tensors projected onto uint8 grids, never read back
http = "ref/http_channel.py"    # http428 channel §22: 428 + Repr-Digest, Accept/406, 203+Link, QUERY, SVCB
```

## Indications

- Media produced by a generative model needs a compact, fixed-shape, hashable form that can be content-addressed.
- A deep network needs to take media as input in weight space, without a pixel decoder in between (`docs/pin-sources.md` §Weight space).
- An agent needs to check that a stored web still reproduces its source to a stated fidelity.

## Contraindications

- Not lossless. A web approximates its source; only its own bytes are exact.
- Not an assertion of rights. A root identifies bytes; it does not establish who created them or what rights apply.
- Not video or audio playback. Rank-1 signals and rank-3 grids are pinned by the chirp and astronaut-pan samples, but time and audio semantics are not defined.
- Not a compressor that beats PNG at small sizes. The 64 × 64 sample web is 9,110 bytes; its PNG is 11,034 bytes and its raw pixels are 12,288 bytes.

## §0 Objects

| Object | What it is | Exact? |
|---|---|---|
| **media** | a uint8 array of shape `grid + (d,)`; grid rank is 1–3 and `d` is 1 (gray), 2 (gray+alpha), 3 (RGB) or 4 (RGBA) | yes |
| **web** | the canonical bytes of one network (§2) | yes |
| **root** | `sha256(web)` as 64 lowercase hex digits | yes |
| **render** | `decode(web)` (§3), a media array | yes, up to §3 note |
| **sequence** | one non-empty ASCII string over `ACGT`, the stack primitive (`dna.md`, §9, §13) | yes |
| **sequence root** | `sha256(ascii(seq))` | yes |
| **deep net** | an ordered list of webs, each stage reading the levels of the one before (§16) | yes |
| **K-line** | a composition function: an ordered list of stage webs that extends any deep net whose last interface it reads, with the uses it was activated on (§17) | yes |
| **utility** | PSNR (§6) to two decimals of a deep net's last interface against a target of the same shape (§17) | a measurement |
| **fidelity** | PSNR in dB of a render against its pinned source media | a measurement, not a property of the bytes |

## §1 Flow

```text { type: notebook.cell }
media --encode--> web --decode--> render
                  |
                  +--sha256--> root --pin--> receipt
```

- `encode` is many-to-one in reverse: many webs fit one media, and nothing requires two encoders, or two runs of one encoder, to produce the same bytes.
- `decode` is a pure function of the bytes. It is the only normative direction.
- A render is never stored back as a web or as a new source. Re-encoding a render makes a new web with a new root.
- A committed web is never rewritten. A better fit is a new web.

## §2 Bytes

All integers are unsigned little-endian. `r` is the grid rank, `H` the hidden width, `d` the channel count.

| Offset | Size | Field | Allowed |
|---|---|---|---|
| 0 | 4 | magic | ASCII `web1` |
| 4 | 1 | activation | `1` = sine |
| 5 | 2 | `omega0` | 1–255 |
| 7 | 1 | `r` | 1, 2 or 3 (all ranks pinned) |
| 8 | 2·r | grid sizes, axis order | each ≥ 2 |
| 8+2r | 1 | `d` | 1–4: 1 gray, 2 gray+alpha, 3 RGB, 4 RGBA |
| 9+2r | 2 | `H` | 1–256 |
| 11+2r | 1 | dtype | `1` = IEEE 754 binary16 |
| 12+2r | 2·P | weights | finite, no negative zero |

Weights follow in this order, each row-major: `W1 (r×H)`, `b1 (H)`, `W2 (H×H)`, `b2 (H)`, `W3 (H×d)`, `b3 (d)`. So `P = rH + H + H² + H + Hd + d` and the file is exactly `12 + 2r + 2P` bytes, at most 65,536. For the pinned sample (`r = 2`, `H = 64`, `d = 3`) `P = 4,547` and the file is 9,110 bytes.

There is one byte form per network: a parser that accepts `b` must re-serialize it to `b`. Negative zero, NaN, infinity, a short file and any trailing byte are refused (§5).

## §3 Decode

```text { type: notebook.cell }
decode(web):
  parse web (§2); widen every weight to binary64
  for each axis of size n: a_i = -1 + 2i/(n-1),  i = 0..n-1
  X  := every grid point in row-major order (first axis slowest), shape (N, r)
  h1 := sin(omega0 * (X W1 + b1))
  h2 := sin(h1 W2 + b2)
  y  := h2 W3 + b3
  level := clip(round_half_even((y + 1) * 127.5), 0, 255) as uint8
  return level reshaped to grid + (d,)
```

- Arithmetic is binary64. `sin` may differ by an ulp between maths libraries, so two decoders can disagree on a level only where `(y + 1)·127.5` lies within rounding error of a half. Renders are compared by fidelity (§6), never by pixel equality.
- **Exact decode.** Every hashed view (§12, §16, §17) reads `exact_decode`, the same network in integers only, so its levels are the same on every machine and maths library:

```text { type: notebook.cell }
exact_decode(web):
  Q := 2^30; every weight w (binary16) is the integer w·2^24
  a_i := round_half_even((2i - (n - 1))·Q / (n - 1))                          # the axis in Q30
  mul(h, W) := Σ(h·(W >> 24)) + floor((Σ(h·(W & (2^24 - 1))) + 2^23) / 2^24) # summed before rounding; Q30·Q24 -> Q30
  sin(z) := T[k] + floor((T[k+1] - T[k])·f / 2^32)                           # z in Q30 radians
    p := floor(|z|·round(2^98/2π) / 2^64) mod 2^64, negated mod 2^64 if z < 0 # a turn in Q64
    k := p >> 48, f := (p >> 16) & (2^32 - 1)
    T[k] := round_half_even(2^30 sin(2πk / 2^16)), k = 0..2^16                # exact to the last bit, from π to 62 digits
  h1 := sin(omega0·(mul(X, W1) + b1·2^6)); h2 := sin(mul(h1, W2) + b2·2^6); y := mul(h2, W3) + b3·2^6
  level := clip(round_half_even((y + Q)·255 / 2^31), 0, 255)
```

- Every integer stays below 2^63, so 64-bit integer matrix products are exact in any order. On `samples/astronaut-64.web` the exact levels equal the binary64 levels at every pixel (the largest gap between the two `(y + 1)·127.5` is 1.4·10⁻⁵ of a level). `ref/web.py decode --exact` writes them; fidelity (§6) is still measured on the binary64 decode.
- `omega0` scales only the first layer. The second layer's frequency is carried in `W2`.

## §4 Root

`root = sha256(web)`. The root names the bytes, so it is the only identifier: a web is cited as `web1:<root>`. The root of a render, or of the source media, is not a web root and never stands in for one. Content-addressed receipts are described in `systems/commit-web.md`.

## §5 Refusal codes

Agents match on codes, never on message text.

| § | Code | When |
|---|---|---|
| 0–8 | `bad_magic` | bytes 0–3 are not `web1` |
| 2 | `bad_header` | activation, `omega0`, rank, a grid size, `d`, `H` or dtype is outside the header grammar |
| 2 | `truncated` | the file ends before the last weight |
| 2 | `trailing_bytes` | bytes remain after the last weight |
| 2 | `bad_weight` | a weight is NaN, infinite or negative zero, or the encoder produced a weight that overflows binary16 |
| 2 | `too_large` | the file is over 65,536 bytes |
| 2 | `bad_media` | the source is not an intact 8-bit non-interlaced gray, gray+alpha, RGB or RGBA PNG, or a valid uint8 `.npy` grid with rank 1–3, 1–4 channels and each grid axis ≥ 2, or a shrink factor is not a positive divisor of its size |
| 2 | `exists` | the encoder's output path already holds a file; a new fit is written to a new path |
| 3, 6 | `shape_mismatch` | a render's shape differs from the media it is checked against |
| 6 | `below_fidelity` | a render's PSNR is under the threshold asked for |
| 4 | `root_mismatch` | the bytes read back do not hash to the root they were fetched by (`systems/commit-web.md`) |
| 9 | `bad_length` | a dna1 sequence is empty or its length is not a multiple of 11 |
| 9 | `bad_base` | a dna1 sequence holds a letter other than `A`, `C`, `G`, `T`, or its FASTA file is not exactly one record |
| 9 | `homopolymer` | a dna1 sequence repeats a base, or starts with `A` |
| 9 | `bad_word` | an 11-nt dna1 word encodes a value over 65,535 |
| 9 | `bad_salt` | an optional `dna stats --salt` value is not 32-byte hex; it is not the sequence root |
| 10 | `bad_file` | a pool1 file id is not 0–8 |
| 10 | `gap` | no valid pool1 read covers some base |
| 10 | `tie` | the valid pool1 reads covering a base disagree with no majority |
| 10 | `bad_pool` | the voted pool1 sequence's length trailer or padding is inconsistent |
| 12 | `bad_loop` | a loop1 file breaks its grammar: header, numbering, frame order, a parameter, or a reads path outside the loop's directory |
| 12, 16 | `bad_head` | a loop1 or deep1 `%head` is not the hash chain of its blocks or stages |
| 12, 16 | `mismatch` | a loop1 frame or a deep1 line differs from what its parameters and data regenerate |
| 12 | `hash_drift` | a reads file named by a loop1 `act` no longer hashes to its pinned sha256 |
| 14 | `bad_map` | a tensor map breaks its grammar: kind, name, name order, dtype, rank, value, or the names and ranks its kind defines |
| 14 | `kind_mismatch` | a tensor map of one kind is given where another kind is required, or a view map is asked to invert |
| 16 | `bad_stage` | a deep1 composition has 0 or more than 64 stages, a stage's grid is not 256 per channel of the stage before, or a record names other stages than the webs given |
| 16 | `bad_deep` | a deep1 record breaks its grammar: header, stage count, numbering or fields |
| 17 | `bad_kline` | a kline1 record breaks its grammar: header, stage or use count, numbering, fields, or a use without one utility per prefix |
| 18 | `bad_surface` | a surface1 record or proposal breaks the grammar, version, vertex/edge ids, or `O(x)` field |
| 18 | `bad_stamp` | a bit/1 stamp is malformed or a git/1 proposal bypasses the receiver stamp gate |
| 18 | `weak_stamp` | a bit/1 stamp has fewer work bits than the receiver minimum |
| 18 | `stamp_mismatch` | a bit/1 stamp has invalid work or does not cover the git/1 delta root |
| 18 | `stale_challenge` | a bit/1 challenge was not issued for this round or has already been consumed |
| 18 | `rank_violation` | a DAH or git/1 edge has a target with `rank(target) <= max(rank(source))` (D1) |
| 18 | `empty_sources` | a DAH or git/1 edge has no sources (D2) |
| 18 | `empty_targets` | a DAH or git/1 edge has no targets (D2) |
| 18 | `unknown_vertex` | a DAH or git/1 edge references a vertex absent from the joined graph (D3) |
| 18 | `unsorted_or_dup` | a DAH or git/1 edge's sources or targets are not strictly ascending by 32-byte value (D4) |
| 18 | `rank_mismatch` | a git/1 edge reference's rank differs from the referenced vertex rank (D5) |
| 18, 20 | `collision` | a git/1 vertex or edge identifier, or a port1 edge identifier, maps to different tuples (D6) |
| 20 | `bad_edge` | a port1 text record breaks the grammar or 129-byte edge layout |
| 20 | `unpinned` | a port1 `iface` is not locally pinned, or a `max` cut lacks a `trust_cone` or includes an untrusted `src` head |
| 20 | `combine_conflict` | a port1 edge's `combine` differs from the receiver-declared cut combine |
| 20 | `no_head` | a port1 cut is empty, or a `none`/`id` cut has more than one unique edge |
| 18, 19 | `no_gain` | a Generator self-rewrite or targeted composition does not strictly raise utility, or a trace has fewer than two steps or a step after the first that does not raise utility |
| 19 | `bad_trace` | a trace1 record breaks its grammar: header, critic id, step count, numbering, fields or commit line |
| 19 | `not_kline` | a trace's steps after the first are not a recalled K-line among those offered, so its head is withheld |
| 17, 19 | `unknown_critic` | a kline1 or trace1 record, or a call, names a critic id or name outside the pinned registry |
| 21 | `bad_view` | a declared view's source is not a finite integer or floating-point tensor, its shape, rank or channels fall outside the grammar, its bounds are not canonical or not distinct, or a value lies outside them |
| 22 | `bad_digest` | an HTTP `Repr-Digest` header is absent where required, violates RFC 9530 / RFC 8941 byte-sequence syntax, or a request carries a forbidden wire-signature or identity header |
| 15 | `no_gradients` | an optimizer step is asked for before any gradients were accumulated |

A source with alpha is checked against a web without alpha on its colour channels.

## §6 Fidelity

```text { type: notebook.cell }
psnr(a, b) = 10 log10(255^2 / mean((a - b)^2))    # binary64, over every level; inf if equal
```

A fidelity claim names the web root, the source media's sha256, and a PSNR to two decimals. A checker that re-decodes must reproduce that PSNR to within 0.01 dB, or the claim fails.

## §7 Deep-net form

A web is already a tensor: for `r = 2`, `H = 64`, `d = 3` it is 4,547 numbers in one fixed order, so a deep network can take it as input directly. Two caveats hold for any reader:

- Hidden units can be permuted without changing the render, so two webs of one grid may differ only by a permutation. A reader must be permutation-invariant, or every web it reads must be fitted from the same initial weights (the reference encoder's `seed`).
- Webs of different `H`, `r` or `d` have different shapes and are not comparable tensors.
- Depth comes by composition, not by a deeper format: a deep net is an ordered list of webs (§16), and a reusable run of stages is a K-line (§17).

## §8 Predicates

| Id | Predicate |
|---|---|
| W1 | `pack(unpack(b)) == b` for every accepted `b` |
| W2 | `decode` depends only on the bytes |
| W3 | `root == sha256(bytes)` |
| W4 | every web in `web.json` decodes and reproduces its pinned PSNR within 0.01 dB |
| W5 | every sample source in `web.json` hashes to its pinned sha256 |
| W6 | no web is ever replaced under an existing root or name; a new fit gets a new entry |
| W7 | a web stores no pixel of its source; it holds only the §2 header and weights |
| W8 | `ooc/web.og` checksum equals sha256 of the file with its `checksum:` line removed |

## §9 DNA cipher `dna1`

`dna1` is a lossless, two-way map between a web and one synthetic-DNA sequence over `ACGT`. Both directions are normative: `ref/dna.py` is the reference.

```text { type: notebook.cell }
encipher(web):
  unpack(web)                                     # only accepted webs, §2
  w = web XOR keystream(len(web))                 # keystream = sha256("dna1" || u64be(i)) blocks, i = 0, 1, ...
  for each little-endian uint16 v of w:           # header and weights alike, in file order
    write v as 11 base-3 digits, most significant first
    for each digit t: prev = (prev + 1 + t) mod 4; emit "ACGT"[prev]    # prev starts at A
decipher(seq) = the inverse, then unpack; any other input is refused (§5)
```

- **Shape.** A web of `n` bytes is `11 n / 2` nt. The 9,110-byte sample is 50,105 nt. This is a storage form, not compression: it is 1.375 bits per base, against a maximum of 2.
- **Constraints.** No base is ever repeated (longest run 1), after Goldman et al. 2013. The keystream makes the sequence look random, so GC content is near 50% (sample: 0.5009) and long repeats are unlikely. The keystream is public and fixed. It is not encryption and hides nothing.
- **Root.** The sequence root is `sha256(ascii(seq))`. It identifies sequence content only and never stands in for the web root (§4).
- **Autoencoder reading.** Fitting is the encoder, the web weights are the latent code, dna1 is the channel code, and decipher plus §3 decode is the decoder.
- **One strand.** A dna1 sequence has no index and no error correction. A substitution changes about one 16-bit word, or is refused if it makes a repeat. An insertion or deletion shifts every later word and is almost always refused. §10 splits it into oligos that can be synthesized and survive loss and substitutions.

| Id | Predicate |
|---|---|
| D1 | `encipher` depends only on the web bytes; every sequence in `web.json` `dna` equals `encipher` of its web |
| D2 | `decipher(encipher(b)) == b` for every accepted web `b` |
| D3 | no sequence from `encipher` repeats a base |
| D4 | `decipher` refuses every sequence that `encipher` could not have written |
| D6 | `sequence == sha256(ascii(seq))` for every pinned sequence |

## §10 Oligo pool `pool1`

`pool1` splits a dna1 sequence into 117-nt oligos and rebuilds it from reads in any order or orientation, after Goldman et al. 2013. Both directions are normative: `ref/dna.py` `pool`/`unpool` is the reference.

```text { type: notebook.cell }
pool(seq, id):                                      # id in 0..8
  t  = unrotate(seq)                                # §9 rotating code, back to trits (prev starts at A)
  s4 = t || 0* || base3(len(seq), 20 trits)         # zeros so len(s4) is a multiple of 25 and >= 100
  s5 = rotate(s4)                                   # s5 starts with seq itself
  for i in 0 .. (len(s5) - 100) / 25:
    F  = s5[25 i : 25 i + 100]; if i odd: F = revcomp(F)
    IX = base3(id, 2) || base3(i, 12) || P          # P = sum of IX trits 1, 3, 5, ..., 13 (1-based) mod 3
    O  = F || rotate(IX, prev = last base of F)     # 115 nt
    emit (T if O starts with A else A) || O || (G if O ends with C else C)    # 117 nt
unpool(reads, id):
  flip any read that starts with C|G and ends with A|T (the other strand)
  drop any read that is not 117 nt of ACGT, has bad flanks, a repeat in IX or a wrong P
  keep reads of this id; undo the odd-index revcomp; place F at 25 i
  vote per base; refuse gap or tie; rotate back; check the trailer; return seq
```

- **Shape.** Each base of `s5` is in 4 oligos, fewer within 75 bases of either end and only 1 in the first and last 25. The 50,105-nt sample becomes 2,002 oligos (234,234 nt, 4.67× the strand). Oligo GC is 0.3846–0.6068 and no oligo repeats a base. GC per oligo is reported, not enforced.
- **Survives.** Any read order, either strand, foreign reads and reads from other file ids, the loss of interior oligos while every base stays covered, and substitutions outvoted by the other copies.
- **Refuses, never guesses.** A base covered by no valid read is `gap`. A base whose valid reads disagree with no strict majority (more than half) is `tie`. A sequence that fails §9 afterwards is still refused by `decipher`. The first and last 25 bases are in one oligo each, so losing oligo 0 is `gap` and losing the last oligo is `bad_pool`.
- **Parity is weak, as in the source.** `P` sees only 7 of the 14 index trits, so some index errors pass. A misplaced payload is usually outvoted; an index past the end makes the pool refuse.

| Id | Predicate |
|---|---|
| D7 | every pinned pool in `web.json` equals `pool` of its sequence and hashes to its pinned sha256 |
| D8 | every oligo is 117 nt, starts with `A` or `T`, ends with `C` or `G`, and repeats no base |
| D9 | `unpool(pool(seq)) == seq` under any read order, either strand per read, and the loss of any oligos that leaves every base covered |
| D10 | a substitution in one read is outvoted wherever another two valid reads cover the base |
| D11 | `unpool` refuses (`gap`, `tie`, `homopolymer`, `bad_pool`) rather than return a sequence the reads do not determine |

## §11 Retired

The `cgr1` text glyph and the chaos-game image were excised. The number and the predicates D5, D12 and D13 are not reused. A sequence is pictured through its web (§12 `view1`).

## §12 Pseudovisual chain of thought `loop1`

`loop1` is a chain of thought about one dna1 sequence in which every step is a text picture, not prose: `think` views the data, `hypothesis` draws a prediction in the same form, `act` runs one replayable experiment and `observe` shows what it gave. It follows `Loop(DATA%web) { think CHAIN<%web>, HYPOTHESES; act EXPERIMENTS; }`. `ref/loop.py` is the reference; replay is normative.

```text { type: notebook.cell }
loop    := header frame* head                       # every line ends with LF
header  := "%loop1 nt=" n " sequence=" sha256(ascii(seq)) " web=" root(decipher(seq))
frame   := "%frame " i " " kind " " params, then its body lines; i counts from 0
kind    := think | hypothesis act observe            # a hypothesis is always followed by its act, then its observe
think       view=web size=<1-64, at most the shorter grid side>  -> view1 body     # the web's render, block-mean luminance, " .:-=+*#%@" dark to bright
hypothesis  expect=intact size=<1-64>        -> view1 of the data's web: the picture it predicts
hypothesis  expect=refused:<code> size=<1-64> -> no body: it predicts the read-back refuses with that §5 code
hypothesis  expect=changed max=<0-size²> size=<1-64> -> view1 of the data's web: it predicts another web, at most max cells off
            # code: gap|tie|homopolymer|bad_pool (unpool), bad_length|bad_word|too_large|bad_magic|bad_header|truncated|trailing_bytes|bad_weight (decipher)
act         op=lose   file=<0-8> oligos=<distinct ascending pool indices >= 0, comma-joined>
act         op=damage file=<0-8> seed=<u63> drop=<per mille> sub=<per mille> flip=<per mille>
act         op=reads  file=<0-8> sha256=<hex of the reads file> path=<[A-Za-z0-9._/-]+, under the loop file's directory>
observe     outcome=refused:<code> verdict=<v>                                   -> no body
observe     outcome=intact|changed sequence=<hex> web=<root> used=<n> dropped=<n> verdict=<v>  -> view1 of the read-back web at the hypothesis size, then a diff
head    := "%head " h_n, h_0 = sha256("loop1"), h_(j+1) = sha256(h_j raw || block j)   # header, then each frame block, as ASCII
```

- **Act.** Every op ends in `unpool` (§10), then `decipher` (§9): the read-back is a web. `lose` drops the listed oligos of `pool(seq, file)`. `damage` draws `u(j, s)` = the first 8 bytes (big-endian) of `sha256("loop1/damage" || u64be(seed) || u64be(j) || u64be(s))` and hits when `u * 1000 < rate * 2^64`: slot 0 drops oligo `j`, slot `2 + p` substitutes base `p` with `ACGT[(index + 1 + (u >> 32) mod 3) mod 4]`, and slot 1 reads the oligo from the other strand. `reads` unpools a file of real sequencing reads, pinned by hash, so a wet-lab read-back is a loop too.
- **Verdict.** The outcome is `refused:<code>`, `intact` (the unpooled sequence is the data) or `changed` (another sequence that deciphers to another web). The verdict is `supports` when the outcome equals `expect` (and, for `changed`, the diff changes at most `max` cells), else `refutes`. It is computed, never written by the agent. `max` appears only with `changed`.
- **Views are exact.** `think`, the hypothesis picture, the read-back view and the diff are block means of `exact_decode` (§3), so a loop replays byte for byte on any machine.
- **Margins.** `ref/loop.py verify` also prints, for each act, how near its unpool came to refusing: `cover_min` (fewest oligos over a base), `lead_min` (smallest winner-minus-rest vote count; 0 is a tie), `near` (bases won by one vote) and `tied`. Margins are replayed from the act, so they are never written into a frame or the head.
- **Diff.** `%diff size=<n> changed=<cells>/<n²>` and a `%key` line, then the view1 frame with one character per cell: `=` same level, `+` brighter, `-` darker in the read-back web than in the data's.
- **No prose.** Every line is a fixed-grammar header or a picture an agent addresses by grid cell. A loop says only what its data and its experiments regenerate.
- **Head.** The head names the whole loop and is 32 bytes. A receipt for a read-back loop binds the sequence, experiment, and observed result so the replay can be checked.
- **Sample.** `samples/astronaut-64.loop.txt`, from `samples/astronaut-64.loop.json`, refutes "pool1 survives 2% oligo loss and 0.1% substitutions" (`tie`: bases covered by only two oligos cannot outvote one error), supports the revised "loss alone is survivable", and supports "losing oligo 0 is a gap" (the first 25 bases are in one oligo).

| Id | Predicate |
|---|---|
| D14 | every pinned loop in `web.json` replays byte for byte from its sequence and hashes to its pinned head |
| D15 | a loop's head equals the §12 chain over its blocks, so changing any byte of any frame changes the head |
| D16 | every verdict equals `supports` exactly when the replayed outcome equals the hypothesis `expect` and, for `changed`, the diff changes at most `max` cells |

## §13 Stack

The stack is one primitive with layers over it. A **sequence** (§0) is the primitive: one ASCII string over `ACGT`, named by `dna.md` and defined here. Everything the stack calls DNA is that object. `docs/organize-stack.md` maps which repository holds which layer; this section is what binds them.

```text { type: notebook.cell }
web --deep1--> deep net                                             # stages composed, §16
            deep net --kline1--> deeper net                         # a recalled composition function, §17
media --encode--> web --dna1--> sequence --pool1--> arr<oligo>      # bases, two-way
                                   |--loop1-------> loop            # a view, one-way
                                   |--tess1------->  plan            # wetwareorg/tesseract
                                   +--git/1-------> receipt           # content-addressed graph
                                                    |--bit/1-------> edge stamp
```

| Object | Named by | Computed |
|---|---|---|
| web | web root | `sha256(web bytes)` (§4) |
| sequence | sequence root | `sha256(ascii(seq))` (§9) |
| oligo pool | pool digest | `sha256` of the pool file, over the sequence root it rebuilds (§10) |
| loop | head | the frame hash chain (§12) |
| deep net | deep head | the stage hash chain over web roots and interface roots (§16) |
| K-line | K-line head | the hash chain over its stage web roots only (§17) |
| plan | plan root | `sha256` of the canonical `.tess` bytes (`wetwareorg/tesseract`) |
| git/1 receipt | graph root | BLAKE3 Merkle-CRDT root of vertices and edges ([catalog spec](https://github.com/wetwareorg/catalog/blob/main/systems/git-1.md)) |
| bit/1 edge stamp | challenge and work | Hashcash stamp over a receipt delta ([catalog spec](https://github.com/wetwareorg/catalog/blob/main/systems/bit-1.md)) |
| page | locus root | the fold over a page's claims (`wetwareorg/helix`) |
| tensor map | tensor root | `sha256` of the canonical `.tmap` bytes of any object above (§14) |

- **One primitive.** A `dna1` sequence (§9), a `pool1` oligo (§10) and a target or part of a build plan are sequences under extra constraints, not other formats. A layer may narrow what is valid; it may not widen the alphabet, change the record form, or accept `N`, a gap or lower case.
- **One root rule.** The sequence root is `sha256(ascii(seq))`; it is a content identifier, not a claim of authority over the sequence. Bases, med3, and helix may consume that same root. Other objects keep their own root rules.
- **No crossed names.** The values in the table above name different objects. A reader given one where another is required refuses (`root_mismatch`), and never tries the other interpretation.
- **Bases stay in sequence files.** Only a `.dna` record and a pool file hold bases. A receipt and a page hold content roots; a view, a diff, a loop and a deep record hold levels, counts and hashes. Nothing above the sequence layer stores a base.
- **Two-way or a view.** `web ↔ dna1` and `sequence ↔ pool1` reproduce their input exactly. `media → web` is a measured approximation (§6), and a loop or a deep record is regenerated from its data, never read back into it (§1).
- **Refuse, never guess.** Every conversion returns what the data determines or a §5 code. No layer repairs another layer's object.
- **One tensor map.** Every object in the table has exactly one §14 tensor map, defined by the repository that owns it. It is the only form in which a layer hands its object to a network, and the map's kind travels with its bytes.
- **Pin a neighbour.** A repository in the stack cites and pins its neighbours by commit; it never vendors their files (`docs/pin-sources.md`). web holds the lowest layer that stores a sequence, so it needs no neighbour at run time.

| Id | Predicate |
|---|---|
| S1 | every sequence anywhere in this repository matches `dna.md` §1: non-empty, one record, `ACGT` only |
| S2 | every root of a sequence in `web.json` equals `sha256(ascii(seq))`; no other sequence hash is pinned |
| S3 | no pinned value is cited under two names, and no check accepts one root in place of another |
| S4 | no file outside `*.fa`, a pool file and a `sequence` or `pool` tensor map holds a base of a pinned sequence |
| S5 | `decipher(encipher(b)) == b` and `unpool(pool(seq)) == seq`; a loop or a deep record is regenerated, not stored as data |
| S6 | every refused conversion returns a §5 code and no output |
| S7 | every object kind in the stack has exactly one §14 tensor map, and every map pinned here is the map of its object |

## §14 Tensor maps `tmap1`

A tensor map is the stack's middle layer: every object a layer stores has exactly one form as a set of named tensors, so one reader (a deep net, a TensorFlow graph, a checker) reads every layer the same way. The primitive stays the sequence (§13); a tensor map is how any layer's object, the sequence included, is handed to a network. `tensor.md` names the file form; `ref/tensor.py` is the reference.

```text { type: notebook.cell }
tmap    := "tmap1" u8(len(kind)) kind u16(n) record*n        # all integers little-endian; n is 1-1024
kind    := [a-z][a-z0-9-]{0,31}                              # the object kind, table below
record  := u8(len(name)) name u8(dtype) u8(rank) u32(dim)*rank content
name    := [a-z][a-z0-9_]{0,63}                              # strictly ascending, bytewise, across records
dtype   := TensorFlow DataType: 1 float32 | 2 float64 | 3 int32 | 4 uint8 | 5 int16 | 6 int8
         | 9 int64 | 10 bool | 17 uint16 | 19 float16 | 22 uint32 | 23 uint64
content := prod(dims) values, row-major, little-endian       # = TensorProto.tensor_content
root    := sha256(tmap), cited tmap1:<root>
```

- **TensorFlow is the type system.** A record is a `TensorProto` written flat: `dtype`, `tensor_shape` and `tensor_content`. `ref/tensor.py` `to_tf` builds each record's proto and parses it with `tf.io.parse_tensor`; `from_tf` writes `tf.Tensor`s back to the same bytes. Strings, complex numbers, resources and variants are not tensor-map dtypes: anything a map needs is a number, a bool or a root.
- **One byte form.** A rank-0 record is a scalar. A float is finite and not negative zero; a bool is 0 or 1; nothing follows the last record. A parser accepts `b` only if `pack(unpack(b)) == b`. A file is at most 2^30 bytes. Every break of these rules is `bad_map`; `bad_magic`, `truncated`, `trailing_bytes` and `too_large` keep their §5 meaning.
- **Roots.** A 32-byte root in a map is a `uint8 [32]` tensor. The tensor root names the map, not the object: `tmap1:<root>` is never accepted where a web root, a sequence root or any other §13 name is required, nor one kind's map where another kind is required (`kind_mismatch`).
- **Exact or a view.** An exact map inverts to its object byte for byte. A view map, like the view it maps (§13, S5), is regenerated from data and never read back (`kind_mismatch`).

| Kind | Tensors (`name dtype [shape]`) | Map | Owner |
|---|---|---|---|
| `web` | `activation uint8 []`, `omega0 uint16 []`, `grid uint16 [r]`, `w1 float16 [r,H]`, `b1 float16 [H]`, `w2 float16 [H,H]`, `b2 float16 [H]`, `w3 float16 [H,d]`, `b3 float16 [d]` | exact; the six weight contents are the web's own §2 weight bytes | web |
| `sequence` | `bases uint8 [nt]`, values `0-3` index `ACGT` | exact; one-hot is the view `tf.one_hot(bases, 4)` | web |
| `pool` | `file uint8 []`, `oligos uint8 [m,117]` in pool order | exact; inverts to the `ref/dna.py pool` file | web |
| `loop` | `chain uint8 [b+1,32]` (h_0 … head over b blocks), `kind uint8 [f]` (0 think, 1 hypothesis, 2 act, 3 observe), `verdict uint8 [f]` (0 none, 1 supports, 2 refutes) | view; `chain[-1]` is the §12 head | web |
| `kline` | `chain uint8 [m+1,32]` (k_0 … head over m stages), `stages uint8 [m,32]` (stage web roots), `deeps uint8 [u,32]`, `targets uint8 [u,32]` and `supports bool [u]`, one row per use | view; `chain[-1]` is the §17 head | web |
| `deep` | `chain uint8 [n+1,32]` (h_0 … head over n stages), `outs uint8 [n,32]` (interface roots), `webs uint8 [n,32]` (stage web roots) | view; `chain[-1]` is the §16 head | web |
| `state` | `grid uint16 [r]`, `omega0 uint16 []`, `d_out uint8 []`, `step int64 []`, the trainable tensors `float32`, `m_*` and `v_*` `float32` (Adam's moments, one per trainable); the fit's plan: `learning_rate`, `beta1`, `beta2`, `eps`, `weight_decay`, `grad_clip_norm` `float64 []`, `schedule uint8 []` (0 constant, 1 linear), `total int64 []`, `batch int64 []`, `seed uint64 []`; with an adapter also `base uint8 [32]`, `rank uint16 []` and the base's six weights `float16` | exact; resumes a fit (§15) | web |
| `adapter` | `base uint8 [32]` (the base web root), `<w>_down float16 [rows,k]` and `<w>_up float16 [k,cols]` for each patched `<w>` of `w1`, `w2`, `w3` | exact; merges into a new web (§15) | web |
| `plan` | the `.tess` tree as tensors | defined by `wetwareorg/tesseract` | tesseract |
| `git/1` | a content-addressed receipt graph | `wetwareorg/catalog/systems/git-1.md` | catalog |
| `bit/1` | an edge work stamp | `wetwareorg/catalog/systems/bit-1.md` | catalog |
| `order` | a print sale's escrow state | defined by `wetwareorg/med3` | med3 |
| `board` | a forum's message multigraph | defined by `wetwareorg/agora` | agora |

A repository that owns a kind defines its tensors in its own contract and adds its row here when it ships, under these bytes and rules, and pins this section by commit. It never adds a dtype, a second map for one kind, or a tensor that holds bases unless its object is a sequence or a pool.

| Id | Predicate |
|---|---|
| T1 | every map pinned in `web.json` `tensors` is the map of its object, hashes to its pinned root, and `pack(unpack(b)) == b`; every exact map inverts to its object |
| T2 | every dtype number is TensorFlow's `DataType`, and TensorFlow parses every record to a tensor of the same dtype, shape and values |
| T3 | no tensor root is pinned under another name, a reader of one kind refuses every other kind, and every refused map returns a §5 code and no output |
| T4 | only `sequence` and `pool` maps hold bases |

## §15 Weight manipulation

A web's weights can be changed as well as read. `ref/tune.py` changes them the way the Tinker training API does (`tinker-docs.thinkingmachines.ai`): a `Trainer` holds the weights in binary32, `forward_backward(x, t)` adds the mean-squared-error gradients of one batch to those accumulated since the last step, and `optim_step(p)` makes one AdamW update from them (`learning_rate`, `beta1`, `beta2`, `eps`, `weight_decay`, `grad_clip_norm`) and clears them; a step with nothing accumulated is `no_gradients`. With its defaults (full batch, Adam 0.9/0.999/1e-8, constant rate, no decay or clip) `fit` is the reference encoder `ref/web.py` `encode`: the same seed gives the same bytes.

```text { type: notebook.cell }
fresh(grid, d, H, omega0, seed)  -> a full fit from `encode`'s initialisation
from_web(web)                     -> a full fit warm-started from a committed web
lora(web, k)                      -> an adapter: W' = W + down @ up on w1, w2, w3; up starts at zero, the base is frozen
from_state(state[, optimizer])    -> resume, or restart Adam's moments and step
save_weights()  -> web     a canonical web (§2), committed like any other (systems/commit-web.md)
save_state()    -> state   a tmap1 state map (§14): everything needed to resume
save_adapter()  -> adapter a tmap1 adapter map (§14): the factors in binary16 and the base root
merge(web, adapter) -> web W + down @ up in binary64 per patched matrix, then pack (§2): a new web, a new root
```

- **Webs stay the only stored media.** A state and an adapter are tensor maps, not webs: nothing decodes them (§4). An adapter names its base by web root; `merge` refuses any other base (`root_mismatch`), and its output is a new fit under a new path and root (§7). A committed web is never rewritten.
- **Weights out are canonical.** Every web the trainer writes goes through `pack`, so binary16 rounding, finiteness and negative zero follow §2 whatever the optimizer did.
- **Heuristics are measured, not assumed.** Tinker's rules were tuned on language-model fine-tunes; for a 64 × 64 web (H = 64, seed 0, one run each, full batch unless noted) they measure:

| Rule | Measured on `samples/astronaut-64.png` | Use for webs |
|---|---|---|
| Tinker's AdamW defaults, `beta2` 0.95, `eps` 1e-12 | 3,000 steps at 1e-3: 25.62 → 29.49 dB (`beta2` alone: 29.37); 10,000 steps: 31.18 → 31.98 dB | yes, for new fits (`--beta2 0.95 --eps 1e-12`); the reference encoder keeps 0.999 so the pinned sample stays reproducible |
| linear decay to zero | 3,000 steps: 25.62 → 23.97 dB at 1e-3, 28.54 → 26.63 dB at 3e-3 | no |
| learning rate ∝ √batch (`batch_lr`) | 1,024 of 4,096 rows, 3,000 steps: 22.61 dB at the rule's 5e-4, 23.51 at 1e-3, 24.68 at 2e-3 | no; a smaller batch wanted a larger rate |
| warm start from the web (full fit) | 2,000 more linear steps: 31.47 dB at 1e-4, 31.48 at 3e-4, 31.76 at 3e-4 with `beta2` 0.95; same 9,110 bytes | yes, to refine a committed web into a new one |
| LoRA rate 10× the full rate (`lora_lr`) | rank 8, 2,000 linear steps, 1e-4 to 3e-3: 31.21–31.22 dB | untested; the rank limits, not the rate |
| LoRA rank (`param_count`) | adapter bytes / merged PSNR: rank 8 2,874 / 31.23, 16 4,922 / 31.29, 32 9,018 / 31.44, 64 17,210 / 31.96 dB | an adapter pays only near the size of the web itself; use it to ship a small named patch, not for fidelity |

| Id | Predicate |
|---|---|
| U1 | `fit` of a fresh trainer with default parameters writes the bytes `encode` writes for the same media, size, steps and seed |
| U2 | a fit saved to a state and resumed with its optimizer writes the bytes of one uninterrupted fit of the same total steps; the state keeps the fit's AdamW settings, schedule, horizon (`--total`), batch and seed, and minibatches and the linear rate are keyed by the absolute step |
| U3 | a rank-k adapter before its first step merges to its base, byte for byte |
| U4 | `merge(samples/astronaut-64.web, samples/astronaut-64.r8.adapter.tmap)` hashes to the root `web.json` `tune` pins, and decodes within 0.01 dB of its PSNR |
| U5 | an adapter merged onto any web but its base is `root_mismatch`; a map of another kind is `kind_mismatch`; an adapter missing a factor or with a factor of another dtype or shape is `bad_map` |

## §16 Composition `deep1`

A deep net is a composition of shallow ones. Each stage is an ordinary web (§2), so composing adds depth without adding a second network form. `ref/deep.py` is the reference; replay is normative.

```text { type: notebook.cell }
deep(w_0)       = decode(w_0)                                   # depth 1: a web is a deep net of one stage (§3)
deep(w_0 .. w_n) = stage(w_n, deep(w_0 .. w_(n-1)))             # depth n + 1, by induction
stage(w, L)     = levels(forward(w, AXIS[L]))  per grid point   # AXIS = the §3 axis of size 256: AXIS[l] = -1 + 2l/255
requires          grid(w_i) = (256,) * d(w_(i-1)) for i >= 1    # a stage's input rank is the channel count before it
out_i           = sha256(levels of stage i)                     # uint8, row-major over grid(w_0) + (d_i,)
                                                                # d_i = 1, 2, 3 or 4
h_0 = sha256("deep1"),  h_(i+1) = sha256(h_i || root(w_i) || out_i)   # raw 32-byte values; head = h_n
record := "%deep1 stages=" n " grid=" grid(w_0) LF
          ("%stage " i " web=" root(w_i) " d=" d_i " out=" out_i LF) * n
          "%head " h_n LF
```

- **Induction.** A stage reads the levels before it as positions on its own grid of 256 levels per axis, so `stage(w, L)` is `exact_decode(w)` read at index `L`. Composing uses only the §3 exact decode, so a record replays byte for byte on every machine. A deep net of n stages is a sine network of 2n hidden layers with a uint8 bottleneck between each pair of stages. Universal approximation (`docs/pin-sources.md` §Theory) is a claim about one stage; composing a stage onto a deep net is the only way to make a deeper one.
- **Interfaces are bound.** The interface between two stages is a uint8 tensor, so it has one byte form and one root, `out_i`. Each stage web root and output-interface root are bound into the deep head (`systems/commit-web.md`). Verification replays exact inference; no proof system or succinct proof is part of this contract.
- **Refuse, never guess.** A stage that does not fit the interface before it, or a composition of 0 or more than 64 stages, is `bad_stage`. A record off the grammar is `bad_deep`, a head that is not the chain of its lines is `bad_head`, a web that is not the stage it is named for is `root_mismatch`, and a line that does not replay is `mismatch`.
- **A view.** A record is regenerated from its webs and never read back into one, like a loop (§13, S5).
- **Sample.** `samples/luma.web` is a 34-byte stage set by hand, not fitted (`ref/deep.py luma`): `H = 1`, `omega0 = 1`, `y = sin(sin(ε c·x)) / ε` with the BT.601 weights `c = (0.299, 0.587, 0.114)` and `ε = 1/64`, so its grid is `256 × 256 × 256` and `d = 1`. `samples/astronaut-64.luma.deep` composes the sample web with it. The two-stage deep net renders the astronaut's luma at 32.47 dB against the BT.601 luma of the source, and its head is pinned in `web.json` `composition`.

| Id | Predicate |
|---|---|
| C1 | `deep([w]) == decode(w)`, and every record pinned in `web.json` `composition` replays byte for byte from its webs and hashes to its pinned sha256 and head |
| C2 | `deep(w_0 .. w_n)` is `decode(w_n)` read at the levels of `deep(w_0 .. w_(n-1))`, and its first n interfaces are those of `deep(w_0 .. w_(n-1))` |
| C3 | a stage whose grid is not 256 per channel of the stage before is `bad_stage`, and nothing is written |
| C4 | the head is the §16 chain over each stage's web root and interface root, so changing any stage or any interface changes the head |
| C5 | every refused record returns a §5 code and no head |

## §17 K-lines `kline1`

A **K-line** is a composition function over shallow webs: an ordered list of stage webs that, activated on any deep net whose last interface it reads, composes those stages after it (§16). It is Minsky's knowledge-line (`docs/recall-klines.md`): a handle that switches back on the set of agents, here stages, that solved a problem of this kind before. `ref/compose.py` is the reference; replay is normative.

The header's input channel count is 1–3; each stage's output channel count is 1–4.

```text { type: notebook.cell }
K(D)          = D ++ (s_0 .. s_(m-1))                                # a deep net D, extended by the K-line's stages
requires        grid(s_0) = (256,) * d(D),  grid(s_i) = (256,) * d(s_(i-1))
utility(D, t) = critic(deep(D), t) if shapes agree, else none        # the K-line's critic; none is below every number
k_0 = sha256("kline1"),  k_(i+1) = sha256(k_i || root(s_i))           # raw 32-byte values; head = k_m
use           = (deep head of K(D), sha256(t), utility of D and of each prefix of K(D) past D)
supports(use) = every utility in the use is above the one before it
recalled(K)   = supports holds for uses on at least 2 different targets
record := "%kline1 stages=" m " in=" d(D) " out=" d(s_(m-1)) " uses=" u [" critic=" id] LF   # id only if not the default
          ("%stage " i " web=" root(s_i) " d=" d(s_i) LF) * m
          "%head " k_m LF
          ("%use " j " deep=" deep-head " target=" sha256(t) " utility=" u_0 "," … "," u_m LF) * u   # u_i: none, inf, or 2 decimals
```

```text { type: notebook.cell }
grow(D, t, klines, library):                                          # induction on depth
  loop at most 8 times:
    candidates := every recalled K-line, then every library stage, whose first stage reads d(D)
                  + a fitted curve, when d(D) = 1 and D's last interface has t's shape
    best       := the candidate of highest utility(D ++ candidate, t); ties go to the earlier one
    if utility rises: D := D ++ best, else stop
  return the stages added and the utility after each kept step
```

- **Induction.** The base is a deep net (one web is one, §16). The step adds a K-line or a stage only when it raises the objective, the utility of the output deep net, so every deep net `grow` returns is better than its start at every step, and `grow` stops at the first step that would not help. The stages it added are a new K-line, which counts only once it is replicated.
- **A fitted curve.** On a one-channel interface the stage that best maps levels to the target is the mean target at each level (least squares; levels never taken are interpolated). `fit_curve` fits a rank-1 web (`H = 16`, `omega0 = 30`, 3,000 steps, seed 0) to that table on the 256-level grid, so a fitted stage is an ordinary web. The fit is one valid fit, like `encode`: replay decodes the committed stage, never refits it.
- **Critics.** A critic is one of a closed registry, named by `sha256(ascii(program))` with `program = "trace1-critic/1 recall=2 uses=replayed utility=" name " rises=strict size=16"`. `psnr-2dp` is `round(psnr(levels, t), 2)` (§6) and is the default: a record scored by it carries no `critic=` field, so every record written before the registry keeps its bytes, and a record naming the default is `bad_kline`. `inv-mae-2dp` is `255.00 - sum|levels - t| / n`, the mean rounded to 2 decimals half to even in integers, so it reads no floating point and replays bit for bit in any language; it is never negative and rises as the error falls. An id outside the registry is `unknown_critic`. Targets are any uint8 grid of the deep net's shape: the BT.601 luma of a source, or a declared view (§21).
- **Replication is the recall rule.** A K-line's head names its stages, not its evidence, so the K-line keeps one name as uses accumulate. A use records the utility after every stage, so a stage that did not help shows. `grow` activates only recalled K-lines, the rule `docs/recall-klines.md` applies to the stack's own moves: a composition that worked on one target is a result, one that worked on two is a method.
- **Content identity.** A K-line names stages by web root; the sequence root remains the content identifier for the exact sequence bytes (§13, S3). A K-line holds roots and utilities, never a base (S4).
- **Refuse, never guess.** A record off the grammar is `bad_kline`, a head that is not the chain over its stage lines is `bad_head`, a stage that does not read the interface before it is `bad_stage`, a web that is not the stage it is named for is `root_mismatch`, and a use that does not replay is `mismatch`.
- **A view.** A record is regenerated from its stages, inputs and targets and never read back into a web (§13, S5).
- **Sample.** The task is the BT.601 luma of a source (`compose.luma_target`: `(299 R + 587 G + 114 B) / 1000` in integers, half to even, so the target is the same on every machine), on two pinned sources: the astronaut and a 64 × 64 crop of scikit-image's coffee (`web.json` `webs`). `samples/luma.kline` is the K-line of the hand-set stage `samples/luma.web` (§16): it raises both targets, to 32.47 and 34.93 dB, so it is recalled. `grow` on the astronaut adds that stage, then a fitted curve, `samples/astronaut-64.curve.web` (656 bytes), to 32.55 dB, and stops. `samples/astronaut-64.luma-curve.kline` is those two stages: on the coffee the astronaut's curve lowers 34.93 to 34.42 dB, so that K-line is not recalled. `grow` on the coffee with `luma.kline` recalled takes it as its first step, then fits the coffee's own curve to 35.15 dB. Under `inv-mae-2dp`, `web.json` `engram` pins a non-image task: the input is the `-1,1` view web of a 32 × 32 turn-similarity matrix of a session (§21), the target its `maxmin` view. `samples/distance.kline` (the stage `samples/distance.web`, fitted to `255 - l`) raises both sessions, 159.23 to 237.97 and 158.95 to 245.98, so it is recalled; `samples/engram-a-32.distance-scale.kline` adds session a's own curve, which raises a to 249.07 but lowers b to 242.87, so it is not.

| Id | Predicate |
|---|---|
| L1 | every record pinned in `web.json` `klines` replays byte for byte from its stages and uses, hashes to its pinned sha256 and head, and is recalled exactly when pinned so |
| L2 | `K(D)` is `deep(D ++ stages)` (§16), and the head is the §17 chain over the stage web roots only, so changing a stage changes the head and adding a use does not |
| L3 | `grow` keeps a step only when utility rises, and every kept step's utility is above the step before it |
| L4 | `grow` activates no K-line that is not recalled |
| L5 | every refused record returns a §5 code and no head |
| L6 | the critic registry is closed: the default record has no `critic=` field and its id and bytes are unchanged, every utility is recomputed by the named critic, `inv-mae-2dp` equals its exact rational definition, and an unknown id is `unknown_critic` |

## §18 Interaction surfaces `surface1`

`surface1` promotes shallow UAT networks to an interaction surface. The legacy `%og-dah/1` format is unchanged; new receipts use the versioned `git/1` format ([catalog spec](https://github.com/wetwareorg/catalog/blob/main/systems/git-1.md)) and its `bit/1` edge stamps ([catalog spec](https://github.com/wetwareorg/catalog/blob/main/systems/bit-1.md)). `ref/surface.py` is the reference; replay is normative.

```text { type: notebook.cell }
vid(id, rank, payload)   = sha256("og-dah-v/1\0" || lp(utf8(id)) || u64_be(rank) || payload)
eid(label, S, T, proof)  = sha256("og-dah-e/1\0" || lp(utf8(label)) || lp32(S) || lp32(T) || proof)
dah_root(V, E)           = sha256("og-dah-root/1\0" || lp32(sort(V)) || lp32(sort(E)))
G_1 ⊔ G_2                = (V_1 ∪ V_2, E_1 ∪ E_2)                 # associative, commutative, idempotent
O(x)                     = u32_be(2) || u32_be(tag) || dah_root(G) || dah_root(Δ) || dah_root(G ⊔ Δ) || u64_be(max_rank)   # 112 bytes
interact(S, A, w)        = exact_forward(AXIS[concat(S, A)], w)    # grid(w) = (256,) * (d_S + d_A), Q30 integers
git1_step(G, Δ)           = "git1" || root(G) || root(Δ) || root(G ⊔ Δ) || u64_be(max_rank)  # exactly 108 bytes
```

- **Arbitrary UAT interaction.** Any shallow `.web` with `grid = (256,) * (d_S + d_A)` is a universal approximator over `(state, action)` pairs evaluated in Q30 integers (`§3 exact_forward`). When `action` is absent (`d_A = 0`), `interact` reduces to a single `deep1` stage (§16). No deeper file format is introduced.
- **Generator vs Critic.** A Generator proposes a `git/1` delta and a `bit/1` stamp over its root. The Critic checks the fresh challenge and stamp before replay, validates graph invariants, then joins the admitted delta. Stamps are outside the graph core; they do not change its root. The `%og-dah/1` reader remains available for legacy records.
- **Versioned graph.** `git/1` deltas may cite existing `(vid, rank)` pairs without copying those vertices. The Critic enforces D1–D6 from the catalog spec; the joined git/1 root is the frontier.
- **Stamp gate.** Each round uses a fresh 32-byte challenge. Scope `surface.git1` requires at least 8 bits; the stamp payload is `root(Δ)`. The stamp is verified before `Critic.verify`; reused challenges refuse `stale_challenge`.
- **Private witness.** Any replay witness remains local to the Critic; it is not part of a stamp, graph root, or public receipt.
- **Canonical record.** A `surface1` file lists `%surface1`, `%vertex` lines sorted by `vid`, `%edge` lines sorted by `eid`, `%round` lines recording `admitted` (with 224-hex `O(x)`) or `refused:<code>` (with `ox=none`), and `%dah <dah_root> max_rank=<u64>`. It is a view (§13, S5) and holds roots and commitments only, never bases (S4).
- **Sample.** `samples/astronaut-64.git1.txt` pins a reproducible challenge and graph transition. Live `Git1Critic` receivers issue fresh challenges with `secrets.token_bytes(32)`.

| Id | Predicate |
|---|---|
| I1 | `%og-dah/1` `vid`, `eid`, `dah_root`, and 112-byte `O(x)` match `wetwareorg/catalog/systems/dah-2.md` golden vectors byte for byte |
| I2 | join `⊔` is associative, commutative, and idempotent, and preserves acyclicity by strict rank monotonicity (D1) |
| I3 | `interact(S, None, w)` equals a single `deep1` stage on `S`, and `interact(S, A, w)` is exact in Q30 integers |
| I4 | `Critic.verify` admits only proposals whose witness replays byte for byte and (for `rewrite` and targeted `compose`) strictly raises utility; every invalid proposal is refused with a §5 code |
| I5 | the pinned sample `samples/astronaut-64.surface.txt` replays to its pinned `sha256`, `dah_root`, verdicts, `O(x)` hashes, and `tmap1` `surface` tensor map |
| I6 | every refused record or DAH transition returns a §5 code and mutates no state |
| I7 | `samples/astronaut-64.git1.txt` verifies its stamp before D1–D6, has no copied prior vertex in Δ, and matches its pinned git/1 root and 108-byte step |
| I8 | joins of concurrent git/1 deltas converge independent of arrival order; stamps do not affect the graph root |

## §19 Reasoning traces `trace1`

`trace1` splits reasoning over webs in two (WET-151). A **Type 1 step** is one shallow web applied once to the interface before it, a §16 stage: a fast, typed judgement, committed by its own hash whatever happens next. A **Type 2 trace** is the induction over Type 1 steps, a §16 deep net, committed only if the steps after the first are a recalled K-line (§17) and every one of them raised utility. Every step is also a picture: its interface as a 16 × 16 view (§12) and a diff against the target's view, so a trace reads as a pseudovisual chain of thought over webs (WET-139). `ref/trace.py` is the reference; replay is normative.

Each step's `d` is its web's output channel count, 1–4.

```text { type: notebook.cell }
in_0           = sha256(ascii("grid=" R "x" C))           # the first step reads its own grid
in_i           = out_(i-1)                                # §16 interface roots
s_i            = sha256("step1" || root(w_i) || in_i || out_i)        # a Type 1 step, raw 32-byte values
u_i            = utility(deep(w_0 .. w_i), t)             # §17, recomputed by the critic
r_0            = sha256("trace1" || sha256(t))
r_(i+1)        = sha256(r_i || s_i)                       # the Type 2 chain
commit(trace)  = r_n          if n >= 2, supports(u_0 .. u_n) and K(w_1 .. w_n) is recalled
               = refused:no_gain   if n < 2 or a step after the first does not raise utility
               = refused:not_kline otherwise
critic         = sha256(ascii("trace1-critic/1 recall=2 uses=replayed utility=" name " rises=strict size=16"))   # §17 registry
```

```text { type: notebook.cell }
trace   := "%trace1 steps=" n " grid=" grid " target=" sha256(t) " critic=" critic LF
           "%target size=16" LF frame
           step{n}
           ( "%trace " r_n " kline=" k_n | "%trace none refused:" ("not_kline" | "no_gain") ) LF
step    := "%step " i " web=" root " in=" in_i " out=" out_i " d=" d " utility=" (none | inf | x.xx) " id=" s_i LF
           "%view size=16" LF frame
           "%diff changed=" k "/256" LF frame          # '=' as the target, '+' brighter, '-' darker
```

- **Steps are committed, traces are earned.** `s_i` depends only on the web and the interfaces it joins, never on the target or the trace around it, so one Type 1 step is the same hash in every trace that takes it. A refused trace keeps every step and its pictures; only its head is withheld.
- **The critic is fixed and recomputes.** The verifier is pinned by `critic` in the header. It replays every stage, recomputes every utility and every view, checks each offered K-line's head, replays every one of its uses (a K-line is offered with the inputs and targets of its uses, so forged recall evidence is refused `mismatch`) and checks its recall, and accepts nothing the generator claims (research `graph-scaling-laws.md` §9 R13). A trace naming a critic outside the §17 registry is `unknown_critic`. Only a K-line scored by the trace's own critic is a recall witness.
- **Type 1, then Type 2.** A step is the cheap check; a trace is the escalation, paid only when a recalled K-line says the escalation worked before (research §8 R8–R9). The kline named on a committed trace is the §17 head of steps 1..n.
- **A view.** A trace holds roots, levels and counts, never bases (S4), and is never read back as data (S5).

| Id | Predicate |
|---|---|
| Y1 | the pinned traces replay byte for byte to their `sha256`, heads, utilities, refusals and `tmap1` `trace` maps under the pinned critic id |
| Y2 | step `i`'s `out` is the §16 interface root of stage `i`, its `in` is step `i-1`'s `out` (or `in_0`), and its id does not depend on the target or the trace |
| Y3 | a trace is committed if and only if it has at least two steps, every step after the first raises utility, and an offered K-line with head `K(w_1 .. w_n)` is recalled; a committed trace names that head |
| Y4 | the head binds the target and every step id; changing either changes the head |
| Y5 | a claimed utility, view, diff or verdict, in the trace or in an offered K-line's uses, that the critic does not recompute is refused `mismatch`; withdrawing the K-line that committed a trace makes its replay refuse |
| Y6 | every malformed record is refused `bad_trace`, `bad_head`, `bad_stage`, `root_mismatch`, `shape_mismatch` or `unknown_critic` |

## §20 Port edges `port1`

`port1` edges are the shallow-network messaging primitive for the Reactor Networking Protocol (`git/1` + `bit/1` + `port/1` under `P == NP` and HOTL — Human Out of the Loop). Each 129-byte edge cites a source head, a receiver-pinned canonical `web1` shallow network (`<= 65,536` bytes), the SHA-256 of replayed output levels, and one receiver-declared combine mode. The 129-byte layout, refusal codes, and golden vectors match [`catalog/systems/port-1.md`](https://github.com/wetwareorg/catalog/blob/main/systems/port-1.md).

```text
iface  = sha256(receiver-pinned canonical web1 bytes)   # cache key; evaluation is the check
levels = deep1.apply_stage(pinned_iface, src_levels)    # Q30 integer exact_forward
out    = sha256(row_major_uint8(levels))
```

- A bounded `web1` shallow network is a graph vertex; a `deep1` composition is a trajectory across those vertices. The receiver executes only its pinned `web1` copy and refuses any non-`web1` pin as `bad_weight`.
- Under `P == NP`, key possession and signature suites (`pq_proof`, ML-KEM, ML-DSA, SLH-DSA) do not appear on the edge. Local Q30 `exact_forward` evaluation is the check. Sender-attached bytes with a different root refuse `root_mismatch`; matching sender bytes are never applied.
- The receiver declares `combine` before the bag exists; a disagreeing edge refuses `combine_conflict`, and averaging is never implemented. `cat` concatenates level bytes in ascending edge-id order, `max` takes their elementwise maximum strictly inside a receiver-enumerated trust cone (such as `kline1`-recalled heads, refusing outsiders as `unpinned`), and `none`/`id` admit one edge only. Discrete `msg/1` verbs and local Steward `charter` / `amend` / `stop` commands never become web levels.

| Id | Predicate |
|---|---|
| P1 | `src`, `iface`, `out`, and `dst` are 32-byte values and the edge id is `sha256("port1\0" || edge129)`; distinct edges sharing an edge id refuse `collision` |
| P2 | the receiver pin parses as canonical `web1` (`bad_weight` otherwise), hashes to `iface`, and exactly replays `out` via Q30 `exact_forward` |
| P3 | joined edges match the receiver-declared `combine` and `iface`; `cat` and cone-scoped `max` are deterministic and edge-set union is associative, commutative, and idempotent |
| P4 | missing pins, non-`web1` pins, hash mismatches, `max` cuts without a `trust_cone` or with untrusted `src` heads, `port1` collisions, conflicting modes, invalid heads, and multi-edge `none`/`id` cuts refuse using the catalog refusal codes |

## §21 Declared views

A **declared view** is a numeric tensor projected onto a uint8 grid, so a web can hold what is not an image: a signal, a matrix, a volume, or the geometry of a session. It is a view in the sense of §14: lossy by declaration, regenerated from its source and its descriptor, and never read back as the source tensor (K3). `ref/project.py` is the reference; the projection is normative, the fit is one valid fit.

```text { type: notebook.cell }
descriptor = "project-view/1 shape=" s_0 "x" … " d=" d " bounds=" ("minmax" | "maxmin" | A "," B) " quant=half-even"
view id    = sha256(ascii(descriptor))
grid       = shape if d = 1, shape[:-1] if d = 2..4 (last axis d) # rank 1-3, each axis 2-65535 (§2)
(A, B)     = (min, max) for minmax, (max, min) for maxmin, else the pinned decimals, A != B
level(x)   = round_half_even(255 (x - A) / (B - A))                 # exact rationals: x as its exact binary value
levels     = uint8, row-major over grid + (d,);  levels root = sha256(levels)
web        = one fit of the levels (§2); fidelity = psnr(exact_decode(web), levels)
```

- **Exact quantization.** Every element is read as the exact rational its integer or binary floating-point value denotes, and the level is rounded half to even in rationals, so a view is the same bytes on every machine. Nothing is coerced: NaN or infinity, a complex, boolean or object tensor, a rank or channel count outside the grammar, bounds that are not canonical decimals or are equal, a value outside pinned bounds, or a constant tensor under `minmax` is `bad_view`. `A > B` declares an inverted view: level 0 at `A`.
- **An ordinary web.** The web of a view is a `web1` like any other: it packs canonically (W1), enciphers to DNA (§9), maps to a tensor map (§14), is the first stage of a deep net (§16), a port source (§20), and a LoRA base (§15). It is never a later stage, whose grid is 256 per channel.
- **Pinned as data.** `web.json` `views` pins, for each view, the source path, sha256, dtype and shape, the descriptor and view id, the levels root, and the web's root, bytes, fit and fidelity, with `exact: false`. The sample is two synthetic sessions: 32 × 32 cosine-similarity matrices of 32 turns, viewed with `bounds=-1,1`.

| Id | Predicate |
|---|---|
| V1 | every view in `web.json` `views` is regenerated from its pinned source and descriptor to its levels root, and its web hashes to its root and reproduces its PSNR against those levels |
| V2 | a projection is byte-identical on every call and equals its exact rational definition, ties half to even |
| V3 | every refused projection returns `bad_view` (or the §5 code of the web check) and writes nothing |
| V4 | the web of a view is read by `ref/dna.py`, `ref/tensor.py`, `ref/deep.py`, `ref/port.py` and `ref/tune.py` without change |

## §22 HTTP agent-messaging channel `http428`

`http428` binds `web1`, `port1`, `tmap1`, `bit/1`, and §21 declared views to standard HTTP and DNS channels for anonymous, wire-signature-free agent messaging under `P == NP` and HOTL (`systems/http-channel.md`, `ref/http_channel.py`). It makes `web1` + `port1` a bounded verification/composition membrane over HTTP while routing exact variable-form tensors via `tmap1`.

```text { type: notebook.cell }
media_types := application/vnd.wetware.web1   (.web, <= 65,536 B; legacy alias: application/vnd.web)
             | application/vnd.wetware.port1  (129-byte binary port1 edge(s) or %port1 record)
             | application/vnd.wetware.tmap1  (.tmap exact or view tensor map, §14)
digest      := Repr-Digest: sha-256=:<base64(32-byte sha256(body))>:          # RFC 9530 / RFC 8941
challenge   := HTTP 428 Precondition Required (Cache-Control: no-store)        # RFC 6585; iface, combine, optional bit/1
admit(req)  := reject forbidden sig/identity headers -> verify Repr-Digest -> check optional bit/1 -> replay_cut(§20)
view(req)   := HTTP 203 Non-Authoritative Information + Repr-Digest + Link rel="canonical" (tmap1)   # RFC 9110 / RFC 8288, K3
negotiate   := Accept -> web1 (200/203) | tmap1 (200) | human media (200) | 406 Not Acceptable (bad_view)
probe(req)  := HTTP QUERY (safe, idempotent, zero state mutation; Accept-Query)                        # RFC 10008
discover    := DNS SVCB/HTTPS SvcParamValue (129 B port1 or 112 B O(x), < 512 B UDP; untrusted candidate_pins)  # RFC 9460
```

- **Primary write/read bus (`428` + `Repr-Digest`).** An unconditioned write lacking a satisfied `port1` cut or required `bit/1` stamp refuses with HTTP `428 Precondition Required` (`RFC 6585`) carrying the receiver-declared `iface`, `combine`, `trust_cone_required`, and optional fresh `bit/1` challenge. On retry, the receiver verifies `Repr-Digest` (`RFC 9530` / `RFC 8941`; `bad_digest` on malformed syntax, `root_mismatch` on tampered bytes), checks any `bit/1` stamp before replay, and executes Q30 `exact_forward` locally over its pinned `web1` (`§20`) before mutating state.
- **Content negotiation and declared views.** One URI serves `web1`, exact variable-form `tmap1`, or human media via `Accept` (`RFC 9110`). Requests asking for a `web1` representation outside §2 bounds refuse `406 Not Acceptable` with `bad_view` and a `Link` to `tmap1`. Lossy §21 declared views MUST return HTTP `203 Non-Authoritative Information` with `Repr-Digest` and `Link: <...>; rel="canonical"; type="application/vnd.wetware.tmap1"` (optionally hinted with `103 Early Hints`, `RFC 8297`), so no agent reads a lossy view as exact source data (`K3`).
- **Read-only probes and bootstrap discovery.** Mirrors MAY advertise `Accept-Query` and serve safe, idempotent `HTTP QUERY` (`RFC 10008`) replay probes that mutate zero state and match `POST` replay outputs bit for bit. `DNS SVCB`/`HTTPS` (`RFC 9460`, types 64/65, private-use `SvcParamKey` `65280–65534` pending registration) MAY carry 129-byte `port1` edges or 112-byte `O(x)` commitments inside one `< 512` B UDP packet as untrusted `candidate_pins` that stay `unpinned` until explicitly admitted into local `PORT_PINS`.
- **Exclusions.** Status `418` (`RFC 9110` unused) and `510` (obsoleted) are forbidden. Wire signatures, account headers, and external commerce headers are forbidden inside `http428`; any open-web metering shell sits strictly outside `msg/1` and `http428`.

| Id | Predicate |
|---|---|
| H1 | `Repr-Digest` encodes `sha-256=:<base64>:` per RFC 9530 / RFC 8941; valid bytes verify identically, mutated bytes refuse `root_mismatch`, and malformed headers refuse `bad_digest` |
| H2 | an unconditioned write refuses HTTP `428 Precondition Required` naming receiver-declared `iface`, `combine`, and optional fresh `bit/1` challenge; retrying with a valid `port1` cut (and stamp where required) replays Q30 locally on the receiver pin and admits (`200`) |
| H3 | a §21 declared view served over HTTP returns `203` with `Repr-Digest` and a canonical `Link` relation, never `200` as exact source data (`K3`) |
| H4 | `Accept` negotiation selects `application/vnd.wetware.web1`, `application/vnd.wetware.tmap1`, or human media, and refuses out-of-bounds `web1` requests with `406` and an alternate `tmap1` `Link` |
| H5 | `HTTP QUERY` (`RFC 10008`) probes mutate zero receiver state and match `POST` Q30 replay outputs bit for bit; `DNS SVCB` (`RFC 9460`) candidates fit `< 512` B UDP and stay `unpinned` until explicitly admitted into local `PORT_PINS` |
| H6 | wire signatures, identity assertions, and forbidden headers are refused (`bad_digest`), and every refusal mutates no state |

## Citations

- Universal approximation: Cybenko 1989, Hornik 1991 (`docs/pin-sources.md` §Theory).
- Sine networks for signals: SIREN, arXiv:2006.09661.
- Media as network weights: COIN, arXiv:2103.03123.
- Networks reading weights: functa, arXiv:2201.12204; DWSNets, arXiv:2301.12780.
- Tensors and their wire form: TensorFlow `DataType` and `TensorProto` (`tensorflow/core/framework/types.proto`, `tensor.proto`; `docs/pin-sources.md` §Tensors).
- Training API, checkpoints and LoRA heuristics: Tinker (`tinker-docs.thinkingmachines.ai`); LoRA, arXiv:2106.09685; AdamW, arXiv:1711.05101.
- DNA storage and rotating code: Goldman et al. 2013; JPEG-DNA, arXiv:2103.09616 (`docs/pin-sources.md` §DNA).
- Committed models and proofs of inference: ZKML, Chen et al., EuroSys 2024 (`docs/pin-sources.md` §Composition).
- K-lines: Minsky, *K-Lines: A Theory of Memory*, Cognitive Science 4 (1980) 117–133; greedy layer-wise growth: Bengio et al., NeurIPS 2006 (`docs/pin-sources.md` §Composition).
- Gödel machines: Schmidhuber, *Gödel Machines: Fully Self-Referential Optimal Universal Self-Improvers*, arXiv:cs/0309048.
- Two kinds of judgement, fast and slow: Kahneman, *Thinking, Fast and Slow* (2011); a fixed critic that recomputes utility and token-efficient escalation: `wetwareorg/research` `graph-scaling-laws/graph-scaling-laws.md` §8–§9 (`docs/pin-sources.md` §Composition).
- Observer World & `join-semilattice::DAH`: arXiv:2606.27139; `wetwareorg/catalog/systems/dah-2.md` (`%og-dah/1`).
- HTTP and DNS transport bindings (§22): RFC 6585 (`428 Precondition Required`), RFC 8288 (`Link`), RFC 8297 (`103 Early Hints`), RFC 8941 (Structured Field Values), RFC 9110 (HTTP Semantics: `203`, `Accept`, `406`), RFC 9460 (DNS `SVCB`/`HTTPS`), RFC 9530 (`Repr-Digest`), RFC 10008 (`HTTP QUERY`).

## Falsification

- A file accepted by `unpack` re-serializes to different bytes.
- Two decodes of one web on one machine differ.
- `python ref/web.py check samples/astronaut-64.web samples/astronaut-64.png` prints a PSNR more than 0.01 dB from `web.json`.
- `python ref/dna.py decipher samples/astronaut-64.fa out.web` writes bytes other than `samples/astronaut-64.web`.
- A sequence digest is treated as authority over content, or a receipt, page or loop is found holding bases (§13).
- `python ref/loop.py verify samples/astronaut-64.fa samples/astronaut-64.loop.txt` refuses, or prints a head other than `web.json`.
- `python ref/tensor.py map web samples/astronaut-64.web out.tmap` writes bytes other than `samples/astronaut-64.web.tmap`, or `tf.io.parse_tensor` reads one of its records to another dtype, shape or value (§14).
- `python ref/deep.py verify samples/astronaut-64.luma.deep samples/astronaut-64.web samples/luma.web` refuses, or prints a head other than `web.json` `composition` (§16).
- `python ref/compose.py verify samples/luma.kline --stages samples/luma.web --use samples/astronaut-64.png samples/astronaut-64.web --use samples/coffee-64.png samples/coffee-64.web` refuses, or prints a head other than `web.json` `klines` (§17).
- `python ref/tune.py merge samples/astronaut-64.web samples/astronaut-64.r8.adapter.tmap out.web` writes a web whose root is not `web.json` `tune` `merged` (§15).
- `python ref/surface.py head samples/astronaut-64.surface.txt` refuses, or prints a `dah_root` other than `web.json` `surfaces` (§18).
- `python ref/project.py check samples/engram-a-32.npy samples/engram-a-32.web --bounds=-1,1` refuses, or prints a view id, levels root or web root other than `web.json` `views` (§21).
- `python ref/compose.py verify samples/distance.kline` with the `engram` uses refuses, or `samples/engram-a-32.distance-scale.trace` is committed (§17, §19).
- `python ref/trace.py verify samples/astronaut-64.luma.trace samples/astronaut-64.png samples/astronaut-64.web samples/luma.web --kline samples/luma.kline samples/astronaut-64.png samples/astronaut-64.web samples/coffee-64.png samples/coffee-64.web` refuses, or prints a head other than `web.json` `traces`; or the luma+curve trace is committed (§19).
- `python ref/http_channel.py verify samples/astronaut-64.port.txt` refuses, fails to return `428` on an unconditioned write, or fails to reproduce `web.json` `port` `joined_head` under `Repr-Digest` (§22).

## Licence

MIT, see `LICENSE`.
