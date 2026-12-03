# `.tmap`

A tensor map is the middle layer of the wetware stack: every object any layer stores (a web, a sequence, an oligo pool, a loop, a deep net, a build plan, a token, an order, a board) has exactly one form as a set of named tensors, so one deep net, one TensorFlow graph or one checker reads every layer with the same reader. A `.tmap` file is that set written in one canonical byte form, and `sha256` of its bytes is its **tensor root**. This page names the file form; [`docs/follow-agent-contract.md`](docs/follow-agent-contract.md) §14 defines it and governs on any conflict.

```toml
[tmap]
media_type = "application/vnd.tmap"    # vendor tree, not registered with IANA
extension  = ".tmap"
magic      = "tmap1"                   # bytes 0-4
version    = "1.0.0"
dtypes     = "tensorflow/core/framework/types.proto DataType"   # the dtype byte is TensorFlow's own enum
spec       = "docs/follow-agent-contract.md"
reference  = "ref/tensor.py"

[pipeline]
input   = "object --one layer's stored object { .web, .dna, pool1, loop1, deep1, kline1, surface1, trace1; .tess, token, order, board in their repositories }"
process = "map { one kind, named tensors in ascending name order, each a TensorProto: DataType, shape, tensor_content }"
output  = "tensors --fileformat .tmap { root = sha256(bytes), cited tmap1:<root> }"
```

## Axioms

The stack laws S1–S7 (contract §13) hold for this format and are not restated here.

1. **TensorFlow's types.** A tensor record is a `TensorProto` written flat: its `DataType` number, its shape, and its `tensor_content` (row-major, little-endian). `tf.io.parse_tensor` reads every record as written; nothing is converted on the way in.
2. **One byte form.** Names are lowercase and strictly ascending; floats are finite with no negative zero; a bool is 0 or 1; no byte follows the last record. A parser accepts `b` only if re-serializing gives `b`.
3. **Kind is part of the bytes.** A map carries its object's kind, and a reader that needs one kind refuses another (`kind_mismatch`).
4. **Exact maps.** A map of a web, a sequence, a pool, a training `state` or a LoRA `adapter` (contract §15) inverts to the same object. `state` and `adapter` are read back by `ref/tune.py`, never decoded as media.
5. **One-hot is a view.** A `sequence` or `pool` map holds bases as indices `0-3` into `ACGT`; one-hot (`tf.one_hot(bases, 4)`) is a view of that tensor, never a second stored form.
6. **Roots are uint8 [32].** A 32-byte root that crosses a boundary in tensor form is a `uint8` tensor of shape `[32]`, never a string or a pair of integers.
