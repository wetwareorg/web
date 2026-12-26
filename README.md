# web

> **Resurrected legacy engine.** Unarchived 2026-12-26 for integration into the wetware Discord fleet, [`wetwarehq/disco-`](https://github.com/wetwarehq/disco-) ([WET-198](https://linear.app/wetwarehq/issue/WET-198/osdisco)).

**Bounded shallow neural networks (`web1`, `<= 65,536` B, Q30 `exact_forward`) as a receiver-pinned primitive for the wetware Reactor Networking Protocol (`P == NP`, HOTL — Human Out of the Loop).**

> web is academic research material. A web is a lossy approximation of its source, not a copy, a proof of authorship or a licence to it. (Full text: [`DISCLAIMER`](DISCLAIMER).)

## What is this?

A **web** (a `.web` file, defined in [`web.md`](web.md)) is one image saved as the weights of a small neural network instead of as pixels. The network has two hidden layers of 64 sine units. Give it a pixel's position and it returns that pixel's colour. Run it over every position and you get the image back.

This works because of the **universal approximation theorem**: a network of this shape can approximate any reasonable image as closely as you like, given enough units. So one fixed design can hold any image.

Why store media this way:

- **Deep nets can read it directly.** A web is a fixed list of 4,547 numbers, so another network can take it as input with no image decoder in between.
- **Content-addressed.** The sample web is 9,110 bytes. Its SHA-256 hash (its **root**) identifies the exact bytes and lets readers check a fetched copy.
- **It never changes.** A committed web is never rewritten. A better fit is a new web with a new root.

## Try it

```sh
pip install -r requirements.txt
python ref/web.py check  samples/astronaut-64.web samples/astronaut-64.png   # root, size, PSNR
python ref/web.py decode samples/astronaut-64.web out.png                    # rebuild the image
python ref/web.py encode samples/astronaut-64.png my.web                     # fit a new web (~70 s)
python ref/dna.py encipher samples/astronaut-64.web my.fa                     # web -> synthetic DNA
python ref/dna.py decipher samples/astronaut-64.fa  back.web                 # DNA -> the same web bytes
python ref/deep.py verify samples/astronaut-64.luma.deep samples/astronaut-64.web samples/luma.web   # a deep net of two webs
python -m unittest discover -s tests
```

The sample is a 64 × 64 photo of astronaut Eileen Collins (NASA, public domain). Its web rebuilds it at a PSNR of 31.18 dB.

## How a web is built

| Step | What happens |
|---|---|
| **Encode** | Train the network so its output matches the image (10,000 steps of Adam). Then round every weight to 16-bit floats. |
| **Pack** | Write a short header (shape, width, settings) and the weights in one fixed order. There is exactly one valid byte form. |
| **Root** | Hash the bytes with SHA-256. The root names the web. |
| **Decode** | Run the network at every pixel in 64-bit maths and round to 0–255. This is the only step the rules fix exactly. |

The full byte layout, decoder and error codes are in [`docs/follow-agent-contract.md`](docs/follow-agent-contract.md).

## One primitive: the DNA sequence

Across the wetware stack, DNA means one thing: a single sequence over `ACGT`, named by [`dna.md`](dna.md) and identified by `sha256` of its bases. Every layer is built over it, and each layer is named by one value ([`docs/organize-stack.md`](docs/organize-stack.md), contract §13):

| Layer | Repository | Named by |
|---|---|---|
| shallow network (`.web`, `<= 65,536` B) | web | web root (cache key for Q30 `exact_forward` replay) |
| sequence (`.dna`), the base carrier | web | sequence root |
| `arr<oligo>` (`pool1`) | web | pool digest |
| deep net (`deep1`) | web | deep head (trajectory over shallow `web1` nodes) |
| K-line (`kline1`) | web | K-line head (recall predicate for trust cones) |
| interaction surface (`surface1`) | web | DAH root & `git/1` receipt |
| reasoning trace (`trace1`) | web | step ids & trace head |
| port edge (`port1`, §20) | web / [catalog](https://github.com/wetwareorg/catalog/blob/main/systems/port-1.md) | 129-byte edge id & locally replayed joined head |
| chain of thought (`loop1`) | web | loop head |
| any object above, as tensors (`.tmap`) | web ([`tensor.md`](tensor.md)) | tensor root |
| git/1 receipt | [catalog](https://github.com/wetwareorg/catalog/blob/main/systems/git-1.md) | BLAKE3 graph root |
| bit/1 edge stamp | [catalog](https://github.com/wetwareorg/catalog/blob/main/systems/bit-1.md) | Hashcash over a fresh challenge |
| open-web reactor network (`msg/1`) | [helix](https://github.com/wetwareorg/helix) | `git/1` heads, unowned claims & `port/1` edges |
| verdict receipt (`verifier`) | [verifier](https://github.com/wetwareorg/verifier) | receipt digest & binding digest |
| falsification / auto-experiment / reactor loop | [janeway](https://github.com/wetwareorg/janeway), [popper](https://github.com/wetwareorg/popper), [procedure](https://github.com/wetwareorg/procedure) | sandboxed verdicts, local Steward charters & `.pro` specs |

Only sequence files hold bases. A receipt, a page and a loop hold roots and counts; a sequence root identifies content and grants no rights over it.

The universal middle layer is the tensor: every object in the table maps to exactly one set of named TensorFlow tensors ([`tensor.md`](tensor.md), contract §14, [`ref/tensor.py`](ref/tensor.py)). The web, the sequence and the pool maps invert exactly; the loop and the deep maps are views.

```sh
python ref/tensor.py map  web samples/astronaut-64.web out.tmap   # = samples/astronaut-64.web.tmap
python ref/tensor.py show out.tmap                                # kind, root and each tensor's dtype and shape
python ref/tensor.py unmap out.tmap back.web                      # the same 9,110 bytes
```

Weights can be changed as well as read ([`ref/tune.py`](ref/tune.py), contract §15), after the [Tinker](https://tinker-docs.thinkingmachines.ai/tinker/) training API: `forward_backward` and `optim_step`, a resumable `state` map, and LoRA `adapter` maps that merge onto their base web as a new web. Each Tinker heuristic is measured on the sample in §15; Tinker's AdamW `beta2` 0.95 is worth +0.8 dB at 10,000 steps.

```sh
python ref/tune.py fit samples/astronaut-64.png new.web --beta2 0.95 --eps 1e-12 --state new.state.tmap
python ref/tune.py fit samples/astronaut-64.png better.web --from-web samples/astronaut-64.web --steps 2000 --lr 3e-4 --beta2 0.95
python ref/tune.py merge samples/astronaut-64.web samples/astronaut-64.r8.adapter.tmap merged.web
```

## A web as synthetic DNA

The `dna1` cipher ([`ref/dna.py`](ref/dna.py), contract §9) writes a web as one DNA sequence and reads it back to the exact same bytes. Each 2 bytes become 11 bases, and no base ever repeats, so the sequence has no homopolymers. The sample web becomes a 50,105-base sequence ([`samples/astronaut-64.fa`](samples/astronaut-64.fa)) with 50.1% GC.

This is a storage form, not compression.

The `pool1` layer (contract §10) splits that sequence into 2,002 oligos of 117 bases each, after Goldman et al. 2013 ([`samples/astronaut-64.pool.fa`](samples/astronaut-64.pool.fa)). Each oligo carries its own index and a parity check, and each base is in up to 4 oligos. The sequence comes back from reads in any order, from either strand, after some oligos are lost, and after substitutions that the other copies outvote. If the reads do not settle a base, `unpool` refuses with `gap` or `tie` rather than guess.

## Thinking in pictures: `loop1`

A `loop1` file (contract §12, [`ref/loop.py`](ref/loop.py)) is a chain of thought about a sequence in which every step is a text picture an agent can read, not prose. It **thinks** by viewing the data (the web's image as a 16 × 16 character grid), states a **hypothesis** as the picture it expects to see or the refusal it expects, **acts** with one replayable experiment on the oligo pool, and **observes** the web read back from it, as the same grid and a diff grid. The verdict is computed, and the frames are hash-chained, so the 32-byte head names the whole loop.

The sample loop ([`samples/astronaut-64.loop.txt`](samples/astronaut-64.loop.txt)) found a real limit of `pool1`: 0.1% substitutions already cause a `tie` where only two oligos cover a base, while 2% oligo loss alone is survivable.

```sh
python ref/loop.py run    samples/astronaut-64.fa samples/astronaut-64.loop.json my.loop.txt
python ref/loop.py verify samples/astronaut-64.fa samples/astronaut-64.loop.txt   # replay every act; verdicts and head
```

```sh
python ref/dna.py pool samples/astronaut-64.fa pool.fa        # 117-nt oligos
python ref/dna.py unpool pool.fa seq.fa                       # back to the sequence, by majority vote
```

## Deep nets from shallow webs: `deep1`

A deep net is built by induction (contract §16, [`ref/deep.py`](ref/deep.py)). One web is a deep net of one stage. A deep net of n + 1 stages feeds the colour levels of the first n stages into one more web, which reads them as positions on its own grid of 256 levels per channel. Every stage is an ordinary web, so composing needs only the normal decoder.

The interfaces are bound in a hash chain. Each stage contributes its web root and the root of the levels it wrote; replaying the composition checks every link.

The sample ([`samples/astronaut-64.luma.deep`](samples/astronaut-64.luma.deep)) composes the astronaut web with a 34-byte, hand-set stage ([`samples/luma.web`](samples/luma.web)) that turns RGB into luma. The two-stage net renders the astronaut in grey at 32.47 dB against the luma of the source.

```sh
python ref/deep.py run    my.deep samples/astronaut-64.web samples/luma.web     # compose; prints the head
python ref/deep.py decode gray.png samples/astronaut-64.web samples/luma.web    # render the last stage
```

## Compositions as K-lines: `kline1`

A K-line is a composition function over shallow webs (contract §17, [`ref/compose.py`](ref/compose.py)): a list of stages that extends any deep net whose last interface it reads. `grow` builds a deep net by induction. At each step it tries every recalled K-line, every library stage, and a stage fitted to the current interface, and keeps the best one only if the deep net's utility (PSNR against a target) rises. A K-line is recalled only after it raised utility at every stage on two different targets.

On the sample task (the BT.601 luma of a picture), [`samples/luma.kline`](samples/luma.kline) raises both the astronaut and the coffee and is recalled. The astronaut's fitted curve ([`samples/astronaut-64.curve.web`](samples/astronaut-64.curve.web)) lifts the astronaut from 32.47 to 32.55 dB but drops the coffee from 34.93 to 34.42 dB, so [`samples/astronaut-64.luma-curve.kline`](samples/astronaut-64.luma-curve.kline) is not recalled.

```sh
python ref/compose.py grow samples/coffee-64.png samples/coffee-64.web --recall samples/luma.kline samples/luma.web
python ref/compose.py verify samples/luma.kline --stages samples/luma.web \
  --use samples/astronaut-64.png samples/astronaut-64.web --use samples/coffee-64.png samples/coffee-64.web
```

## Interaction surfaces: `surface1`

A `surface1` ledger (contract §18, [`ref/surface.py`](ref/surface.py)) keeps the legacy `%og-dah/1` reader unchanged and adds versioned `git/1` receipts with `bit/1` edge stamps. The Generator proposes graph deltas; the Critic checks a fresh challenge and stamp before replay and joining. See the [catalog git/1](https://github.com/wetwareorg/catalog/blob/main/systems/git-1.md) and [bit/1](https://github.com/wetwareorg/catalog/blob/main/systems/bit-1.md) specifications.

```sh
python ref/surface.py check samples/astronaut-64.surface.txt
python ref/surface.py head  samples/astronaut-64.surface.txt
python ref/surface.py verify samples/astronaut-64.git1.txt
```

## Reasoning traces: `trace1`

A `trace1` record (contract §19, [`ref/trace.py`](ref/trace.py)) reads a deep net as reasoning. Each shallow web applied once is a **Type 1 step**: committed by its own hash, scored against a target, and drawn as a 16 × 16 picture with a diff against the target's picture. The deep net is a **Type 2 trace**, the induction over those steps, and its head is committed only if the steps after the first are a recalled K-line and each raised utility. A fixed critic, pinned in the header, recomputes every value (WET-153 §9 R13).

[`samples/astronaut-64.luma.trace`](samples/astronaut-64.luma.trace) is committed by `samples/luma.kline`. [`samples/astronaut-64.luma-curve.trace`](samples/astronaut-64.luma-curve.trace) raises utility at every step (32.47 then 32.55 dB) but is refused `not_kline`, because its K-line did not hold on the coffee; its three steps stay committed.

```sh
python ref/trace.py verify samples/astronaut-64.luma.trace samples/astronaut-64.png \
  samples/astronaut-64.web samples/luma.web \
  --kline samples/luma.kline samples/astronaut-64.png samples/astronaut-64.web samples/coffee-64.png samples/coffee-64.web
python ref/trace.py head samples/astronaut-64.luma-curve.trace
```

## Declared views and critics

A declared view (contract §21, [`ref/project.py`](ref/project.py)) projects a numeric tensor onto a uint8 grid with exact rational arithmetic, half to even, so a web can hold a signal, a matrix or the geometry of a session. The view is lossy by declaration and never read back as the source. [`samples/engram-a-32.npy`](samples/engram-a-32.npy) is a 32 × 32 turn-similarity matrix; its view web is [`samples/engram-a-32.web`](samples/engram-a-32.web).

K-lines and traces are scored by a critic from a closed registry (contract §17). PSNR stays the default, so the luma records keep their bytes; `inv-mae-2dp` is `255.00 - MAE` in integers. [`samples/distance.kline`](samples/distance.kline) maps similarity to distance on two sessions and is recalled; [`samples/engram-a-32.distance-scale.trace`](samples/engram-a-32.distance-scale.trace) is refused `not_kline`.

```sh
python ref/project.py check samples/engram-a-32.npy samples/engram-a-32.web --bounds=-1,1
python ref/project.py grid samples/engram-a-32.npy /tmp/a.npy --bounds maxmin
python ref/project.py grid samples/engram-b-32.npy /tmp/b.npy --bounds maxmin
python ref/compose.py verify samples/distance.kline --stages samples/distance.web \
  --use /tmp/a.npy samples/engram-a-32.web --use /tmp/b.npy samples/engram-b-32.web
```

## HTTP agent-messaging channel: `http428`

`http428` (contract §22, [`systems/http-channel.md`](systems/http-channel.md), [`ref/http_channel.py`](ref/http_channel.py)) binds `web1`, `port1`, `tmap1`, `bit/1`, and §21 declared views to standard HTTP and DNS primitives with zero wire signatures (`P == NP`, HOTL): `428 Precondition Required` + `Repr-Digest` (`RFC 6585` / `RFC 9530`) on writes, `203 Non-Authoritative Information` + `Link` (`RFC 9110` / `RFC 8288`) on lossy views, `Accept` / `406` negotiation between `web1` and exact `tmap1`, optional safe `HTTP QUERY` (`RFC 10008`) replay probes, and `< 512` B `DNS SVCB` (`RFC 9460`) untrusted `candidate_pins`.

```sh
python ref/http_channel.py verify samples/astronaut-64.port.txt
```

## What is in this repository

| Path | What it covers |
|---|---|
| [`DISCLAIMER`](DISCLAIMER) | The one-line notice. Agents read it first. |
| [`web.md`](web.md) | The `.web` file format: extension, media type, magic and axioms. |
| [`dna.md`](dna.md) | The `.dna` sequence form: the stack primitive, its alphabet, root and axioms. |
| [`tensor.md`](tensor.md) | The `.tmap` tensor map: every stack object as named TensorFlow tensors. |
| [`docs/organize-stack.md`](docs/organize-stack.md) | Where each wetware repository sits over the primitive, and the value each boundary carries. |
| [`docs/recall-klines.md`](docs/recall-klines.md) | The K-lines: the moves that worked in more than one chain of thought, and what to reactivate for each. |
| [`docs/read-repository.md`](docs/read-repository.md) | Where to start: which file to read for which task. |
| [`docs/follow-agent-contract.md`](docs/follow-agent-contract.md) | The rulebook: bytes, decoder, root, error codes and checks. It wins if files disagree. |
| [`docs/pin-sources.md`](docs/pin-sources.md) | The theorems, papers and sample image, each pinned. |
| [`docs/vary-cybernetics.md`](docs/vary-cybernetics.md) | Design notes on linking webs to deep nets and to living neurons (hypotheses only). |
| [`skills/encode-media.md`](skills/encode-media.md) | Fitting a web to an image. |
| [`skills/decode-web.md`](skills/decode-web.md) | Rebuilding an image and checking a web. |
| [`skills/project-view.md`](skills/project-view.md) | Projecting a numeric tensor onto a declared view and fitting a web to it. |
| [`systems/commit-web.md`](systems/commit-web.md) | Content-addressed web and surface receipts. |
| [`systems/http-channel.md`](systems/http-channel.md) | Anonymous HTTP/DNS agent-messaging channel (`http428`, §22). |
| [`ref/web.py`](ref/web.py) | The reference encoder and decoder (Python + numpy). |
| [`ref/dna.py`](ref/dna.py) | The `dna1` cipher and `pool1` oligos: web ↔ synthetic DNA. |
| [`ref/deep.py`](ref/deep.py) | The `deep1` composition: shallow webs into a deep net, interfaces hash-chained. |
| [`ref/compose.py`](ref/compose.py) | The `kline1` K-lines: compositions recalled once they worked twice, deep nets grown by induction. |
| [`ref/project.py`](ref/project.py) | Declared views: numeric tensors projected onto uint8 grids in exact arithmetic. |
| [`ref/surface.py`](ref/surface.py) | Legacy `%og-dah/1` reader and versioned `git/1` receipts with `bit/1` stamps. |
| [`ref/git1.py`](ref/git1.py) | Canonical BLAKE3 git/1 vertices, edges, graph roots, joins, and step commitments. |
| [`ref/bit1.py`](ref/bit1.py) | Canonical bit/1 Hashcash stamps over fresh challenges. |
| [`ref/trace.py`](ref/trace.py) | The `trace1` reasoning traces: shallow webs as committed Type 1 steps, deep nets as Type 2 traces committed only by a recalled K-line. |
| [`ref/loop.py`](ref/loop.py) | The `loop1` pseudovisual chain of thought: think, hypothesize, act, observe. |
| [`ref/port.py`](ref/port.py) | The `port1` 129-byte flat edge and receiver-pinned Q30 `exact_forward` replay (§20). |
| [`ref/http_channel.py`](ref/http_channel.py) | The `http428` HTTP/DNS transport binding (`428` + `Repr-Digest`, `203`+`Link`, `Accept`/`406`, `QUERY`, `SVCB`, §22). |
| [`web.json`](web.json) | Pins for sample sources, web roots, fidelity, and replayable port/surface receipts. |
| [`ooc/web.og`](ooc/web.og) | A compact map of the files, for agents that traverse links. |

## Current status

- Images and declared views of numeric tensors. The format reserves room for audio and video, but nothing checks them yet.
- `web.json` pins content roots and replayable receipts; no external state is required.
- At 64 × 64 a web is smaller than raw pixels (12,288 bytes) and the PNG (11,034 bytes), but not by much. The point is the form, not compression.

## Licence

MIT. See [`LICENSE`](LICENSE). Cited papers and the sample's upstream image keep their own terms.
