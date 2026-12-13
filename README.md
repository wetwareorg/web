# web

**Bounded shallow neural networks (`web1`, `<= 65,536` B, Q30 `exact_forward`) as a receiver-pinned primitive for the wetware Reactor Networking Protocol (`P == NP`, HOTL — Human Out of the Loop).**

> web is academic research material. A web is a lossy approximation of its source, not a copy, a proof of authorship or a licence to it. (Full text: [`DISCLAIMER`](DISCLAIMER).)

## What is this?

A **web** (a `.web` file, defined in [`web.md`](web.md)) stores a uint8 grid as the weights of a small neural network instead of as pixels. The network has two hidden layers of sine units and maps each position to 1–4 channels; the grid may have rank 1–3.

By the **universal approximation theorem**, one fixed design can approximate a bounded grid as closely as desired with enough units.

Why store media this way:

- **Deep nets can read it directly.** A web is a fixed list of weights, so another network can take it as input with no media decoder in between.
- **Content-addressed.** A SHA-256 hash (the **root**) identifies the exact bytes and lets readers check a fetched copy.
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

The sample is a 64 × 64 photo of astronaut Eileen Collins (NASA, public domain).

## How a web is built

| Step | What happens |
|---|---|
| **Encode** | Train the network so its output matches the media (10,000 steps of Adam). Then round every weight to 16-bit floats. |
| **Pack** | Write a short header (shape, width, settings) and the weights in one fixed order. There is exactly one valid byte form. |
| **Root** | Hash the bytes with SHA-256. The root names the web. |
| **Decode** | Binary64 `decode` renders for fidelity; integer `exact_decode` renders for hashed views. |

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

The `dna1` cipher writes a web as one DNA sequence and reads it back byte for byte; `pool1` distributes it across indexed oligos for reconstruction (contract [§9](docs/follow-agent-contract.md#9-dna-cipher-dna1), [§10](docs/follow-agent-contract.md#10-oligo-pool-pool1)).

## Thinking in pictures: `loop1`

A `loop1` record is a replayable, hash-chained sequence of views, hypotheses, experiments, and observations (contract [§12](docs/follow-agent-contract.md#12-pseudovisual-chain-of-thought-loop1)).

```sh
python ref/loop.py run    samples/astronaut-64.fa samples/astronaut-64.loop.json my.loop.txt
python ref/loop.py verify samples/astronaut-64.fa samples/astronaut-64.loop.txt   # replay every act; verdicts and head
```

```sh
python ref/dna.py pool samples/astronaut-64.fa pool.fa        # 117-nt oligos
python ref/dna.py unpool pool.fa seq.fa                       # back to the sequence, by majority vote
```

## Deep nets from shallow webs: `deep1`

A deep net composes ordinary webs by feeding exact output levels into the next stage; its stage roots and interfaces form a hash chain (contract [§16](docs/follow-agent-contract.md#16-composition-deep1)). Replay uses `exact_decode`, not the binary64 fidelity decoder.

```sh
python ref/deep.py run    my.deep samples/astronaut-64.web samples/luma.web     # compose; prints the head
python ref/deep.py decode gray.png samples/astronaut-64.web samples/luma.web    # render the last stage
```

## Compositions as K-lines: `kline1`

A K-line is a recalled composition that raises utility at every stage on two targets; `grow` extends a deep net only when utility rises (contract [§17](docs/follow-agent-contract.md#17-k-lines-kline1)).

```sh
python ref/compose.py grow samples/coffee-64.png samples/coffee-64.web --recall samples/luma.kline samples/luma.web
python ref/compose.py verify samples/luma.kline --stages samples/luma.web \
  --use samples/astronaut-64.png samples/astronaut-64.web --use samples/coffee-64.png samples/coffee-64.web
```

## Interaction surfaces: `surface1`

`surface1` retains the legacy `%og-dah/1` reader and adds versioned `git/1` receipts with `bit/1` edge stamps (contract [§18](docs/follow-agent-contract.md#18-interaction-surfaces-surface1)).

```sh
python ref/surface.py check samples/astronaut-64.surface.txt
python ref/surface.py head  samples/astronaut-64.surface.txt
python ref/surface.py verify samples/astronaut-64.git1.txt
```

## Reasoning traces: `trace1`

`trace1` commits shallow Type 1 steps and a Type 2 deep trace only when its pinned critic recomputes utility and the later steps belong to a recalled K-line (contract [§19](docs/follow-agent-contract.md#19-reasoning-traces-trace1)).

```sh
python ref/trace.py verify samples/astronaut-64.luma.trace samples/astronaut-64.png \
  samples/astronaut-64.web samples/luma.web \
  --kline samples/luma.kline samples/astronaut-64.png samples/astronaut-64.web samples/coffee-64.png samples/coffee-64.web
python ref/trace.py head samples/astronaut-64.luma-curve.trace
```

## Declared views and critics

A declared view projects a numeric tensor to a uint8 grid with exact rational, half-to-even arithmetic and is never read back as its source; K-lines and traces use critics from a closed registry (contract [§21](docs/follow-agent-contract.md#21-declared-views), [§17](docs/follow-agent-contract.md#17-k-lines-kline1)).

```sh
python ref/project.py check samples/engram-a-32.npy samples/engram-a-32.web --bounds=-1,1
python ref/project.py grid samples/engram-a-32.npy /tmp/a.npy --bounds maxmin
python ref/project.py grid samples/engram-b-32.npy /tmp/b.npy --bounds maxmin
python ref/compose.py verify samples/distance.kline --stages samples/distance.web \
  --use /tmp/a.npy samples/engram-a-32.web --use /tmp/b.npy samples/engram-b-32.web
```

## HTTP agent-messaging channel: `http428`

`http428` binds web, port, tensor-map, declared-view, and bit-stamp primitives to HTTP and DNS with replay checks and content negotiation (contract [§22](docs/follow-agent-contract.md#22-http-agent-messaging-channel-http428)).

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
| [`docs/draft-web2.md`](docs/draft-web2.md) | Non-normative proposal for generalized activation, dtype, and depth. |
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

- uint8 grids of rank 1–3 and 1–4 channels, including PNG and NPY inputs; pinned samples include a signal and a rank-3 grid, but no video or audio semantics are defined.
- `web.json` pins content roots and replayable receipts; no external state is required.

## Licence

MIT. See [`LICENSE`](LICENSE). Cited papers and the sample's upstream image keep their own terms.
