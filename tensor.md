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

1. **TensorFlow's types.** Each record is a `TensorProto` with its `DataType`, shape, and row-major little-endian `tensor_content` (contract §14).
2. **One byte form.** Names and values are canonical, and parsers accept only bytes that re-serialize identically (contract §14).
3. **Kind is part of the bytes.** A reader refuses a map whose kind does not match its requested object (contract §14).
4. **Exact maps.** Web, sequence, pool, state, and adapter maps invert to the same object (contract §14, §15).
5. **One-hot is a view.** Sequence and pool one-hot tensors are views of stored base indices (contract §14).
6. **Roots are uint8 [32].** A tensor-form root is a `uint8` array of shape `[32]` (contract §14).
