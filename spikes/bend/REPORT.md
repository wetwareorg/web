# Non-normative spike: Bend 2 for Q30 `exact_forward`

The two complete golden grids matched byte for byte. The CPU results do not
support replacing NumPy, and GPU throughput is unmeasured. This is an isolated
kernel experiment, not a decoder, protocol implementation, or replacement for
the `%og-dah/1` or `surface1` Lean work.

## Reproduce

From the repository root, with Python/NumPy installed in a venv:

```sh
curl -fsSL https://bend-lang.com/install.sh | sh
export PATH="$HOME/.bend/bin:$PATH"
export BEND_NO_TELEMETRY=1
bend version                         # tested: 2.0.40
elan toolchain install leanprover/lean4:v4.34.0
bend spikes/bend/PROOF.bend --verdict # requires Lean 4.34.0 on this Bend release
python spikes/bend/compare.py --threads 1 --repeat 3
python spikes/bend/compare.py --threads 8 --repeat 3
```

The native CPU runner needs Clang 14+. With CUDA 12/13 on Linux or Metal on
macOS, use Clang 19+ (Apple Clang 17+) and pass `--gpu` to `compare.py`. Confirm
that BendRT actually uses the device before reporting a GPU rate: `!` falls back
to CPU without a supported device/toolchain.

## Parity and CPU throughput

Ubuntu 24.04 x86-64 container, eight visible Intel Xeon vCPUs, Bend 2.0.40,
Clang 19.1.1, Python 3.12 and NumPy 1.26.4. Rates are rows/s, median of three
independent executions per thread count. The fork/join tree has depth three
(eight balanced ranges), with up to 65,536 rows per block. Bend's kernel
timing includes splitting/cloning affine inputs and assembling output lists,
but excludes binary compilation, input loading and file writes. Python timing
is the warmed `exact_forward` call on batches of up to 4,096, excluding
coordinate generation and comparison.

| Fixture | Complete grid | Bytes matched | Bend 1 thread | Bend 8 threads | NumPy baseline in 8-thread experiment |
| --- | ---: | ---: | ---: | ---: | ---: |
| `astronaut-64.web` | 4,096 | 12,288 | 3,405 | 9,373 | 24,284 |
| `luma.web` | 16,777,216 | 16,777,216 | 1,184,664 | 2,883,179 | 3,158,460 |

Both modes produced SHA-256
`828e521e7c23f2475642f45b8d01819e5a0428d1214ca735184ad9b97ecac745`
for astronaut and
`bf695381d06b9bf072f4b8bb6d160aff9d03c038cbd632b442fa4f09932d7a65`
for luma. Eight threads improved Bend's throughput by 2.75× and 2.43×,
respectively, but reached only 39% and 91% of the paired NumPy baseline.
No GPU device or CUDA toolkit was available; the `!` call used CPU BendRT.

## Representation and scope

- Python only unpacks `.web`, scales the binary16 weights/biases to Q24, and
  supplies the reference axis and sine tables. Bend computes all three
  affine layers, both sine interpolations, and the final Q30-to-byte conversion.
  Table generation, file validation, and parsing of arbitrary `.web` files are
  outside the port and the benchmark.
- Each signed wide value uses two little-endian `U32` words in two's
  complement. A 32-by-32 product uses four 16-by-16 partial products; signed
  factors subtract the corresponding corrections from the high word.
  `Nat` is used for structural loop fuel and small counters, not wide products.
- As in `exact_matmul`, the dot product accumulates the signed high and unsigned
  low parts of each Q24 weight separately; it adds `2^23` to the **sum** of the low
  products and arithmetic-shifts by 24 before combining. Rounding each product
  first or using a logical shift for negative sums would not match. For the
  reference width limit of 256, bounded Q30 inputs/activations and finite
  binary16 weights give a high dot smaller than `2^54` and a low dot smaller
  than `2^62` in absolute value. The first layer's rank at most three and
  `omega0 <= 255` also keep its scaled affine value within signed 64-bit range.
- Sine phase uses a truncated schoolbook product against the three words of
  `TURN`, retaining bits 64 through 127 including incoming carries. It negates
  the reduced phase for negative arguments, then interpolates with a signed
  slope times an unsigned 32-bit fraction. Output quantization clips outside
  ±1 in Q30 and rounds ties to even in the interior. No floating-point,
  built-in I64/U64, or foreign arithmetic is used in the kernel.
- This is feasible in U32, but carries, signed shifts, and sign corrections
  turn a small NumPy expression into explicit limb arithmetic. The runner's
  fixture table and memory layout are not a general-purpose `.web` reader.

## Proof cost, guarantees and reliability

`bend --verdict` returned `ALL PROOFS CHECK`. The two laws cover the actual
kernel's output clamp (every input to `level` yields a byte) and one arbitrary
fork's observable result when its independent children are evaluated
right-first instead. The latter is a definitional equality for pure calls
with a fixed left-to-right join, not a proof of BendRT scheduling, backend
equivalence, or equality with an independent sequential decoder. Intermediate
overflow arguments above are manual; the limb code and end-to-end parity are
not formally verified.

One authoring session produced a 19-line proof file: the fork law is
reflexivity after reduction, and the range law needs an explicit Boolean case
split with an equality witness to turn a successful comparison into a bound.
The costly part of this experiment was fitting the implementation to Bend's
affine arrays and annotated terms: computed values could not be matched
directly, so the kernel threads array ownership through typed continuations.
There are no tactics to discharge the remaining arithmetic proofs and no
type inference to fill in those continuation signatures. Cold
`--verdict` also builds the BendTT executable with Lean; this is toolchain
setup, not proof authoring time.

Multi-model reliability was **not measured**: this was one authoring run, with
no independent model trials. The verdict is a reproducible acceptance gate,
not a model success rate. A follow-up can freeze the implementation and
`LAWS.bend`, give independent models the same guide, time/attempt budget and
starter proof, and count only unmodified-law solutions that pass
`bend PROOF.bend --verdict`.

## Install and CI

The official installer ran successfully on Ubuntu 22.04 x86-64 (1.73 s) and
twice in clean install directories on each of Ubuntu 24.04 (1.31 s and 1.16 s)
and Ubuntu 26.04 (0.94 s and 0.85 s). These are download/unpack times: the
installer uses curl, tar and a SHA-256 utility but does not install Clang or
Lean. The repository's `ubuntu-latest` runner was Ubuntu 26.04 at the time of
the spike; the full added CI step also passed in a fresh Ubuntu 26.04
container. It pins the same Bend release asset and checksum, pins Elan/Lean
for the verdict, and runs full CPU comparison against both fixtures. The
pins avoid silently changing compiler or verifier versions when the public
installer updates.
