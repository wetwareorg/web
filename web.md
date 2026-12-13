# `.web`

A `.web` file is one piece of static media stored as the weights of a two-hidden-layer sine network. The network maps a position to the value there. The file holds the weights, not the pixels, and `sha256` of its bytes is its root. This page names the file format. [`docs/follow-agent-contract.md`](docs/follow-agent-contract.md) defines it and governs on any conflict.

```toml
[web]
media_type = "application/vnd.wetware.web1"   # vendor tree (legacy alias: application/vnd.web), §22
extension  = ".web"
magic      = "web1"                    # bytes 0-3
version    = "1.0.0"
spec       = "docs/follow-agent-contract.md"
reference  = "ref/web.py"

[pipeline]
input   = "static media --uint8 grid rank 1-3 + 1-4 channels { PNG; npy }"
process = "fit { sine(omega0 * (X W1 + b1)) -> sine(h1 W2 + b2) -> h2 W3 + b3, universal approximation }"
output  = "weights --fileformat .web { binary16 LE, root = sha256(bytes) }"
```

## Axioms

1. **One byte form.** `web1` has one canonical binary16 byte form and is at most 65,536 bytes (contract §2).
2. **Root is identity.** `root = sha256(bytes)`; committed bytes are immutable and a new fit gets a new `web1:<root>` (contract §4).
3. **Two decoders.** Binary64 `decode` defines fidelity, while integer `exact_decode` defines every hashed view (contract §3, §6).
4. **Weights as tensor.** A web is a fixed-length weight vector and readers account for hidden-unit permutation (contract §7).
5. **Content-addressed.** The root identifies the web bytes; no on-chain contract is implied (contract §4).
6. **DNA form.** `dna1` and `pool1` encode a web as a sequence and indexed oligos (contract §9–§10).
7. **Depth by composition.** A deep net is an ordered, hash-chained list of webs (contract §16).
