# `project-view` — hold a numeric tensor as a web

`type: resource.skill` · `spec: agent.skill` · subordinate to `docs/follow-agent-contract.md`, which governs on any conflict.

Project a pinned numeric tensor onto a declared view, fit a web to it, and check both.

## Specification

```json { type: notebook.cell }
{
  "id": "skills/project-view.md",
  "type": "resource.skill",
  "role": "turn a numeric tensor into a declared uint8 view and a web of it, and verify both",
  "reads": ["source .npy", "web.json"],
  "writes": ["*.web", "view grid .npy (optional, never stored back as the source)"],
  "must": ["declare the descriptor", "quantize in exact rationals, half to even", "refuse, never coerce", "never read a view back as the source"],
  "check": ["V1", "V2", "V3", "V4"]
}
```

## Graph

- ← [../docs/follow-agent-contract.md](../docs/follow-agent-contract.md)

## Indications

- An agent holds a numeric tensor that is not an image (a signal, a matrix, a volume, the geometry of a session) and needs it as a bounded, hashable web, a K-line target, a trace target or a port source.

## Contraindications

- Never treat a view or its web as the source tensor: it is lossy by declaration (K3).
- Never pick bounds after looking at which bounds give the best fit; pin them, or declare `minmax` / `maxmin`.
- Never repair a refused tensor. NaN, infinity or a shape outside §21 stays refused.

## Algorithm

```text { type: notebook.cell }
python ref/project.py grid   <src.npy> <view.npy> [--d 1|3] [--bounds=minmax|maxmin|A,B]
python ref/project.py encode <src.npy> <out.web>  [--d 1|3] [--bounds=…] [--hidden 32 --omega0 30 --steps 3000 --seed 0]
python ref/project.py check  <src.npy> <in.web>   [--d 1|3] [--bounds=…] [--root R] [--levels L] [--min-psnr X]

check(src, web, R, L):
  desc := descriptor(shape(src), d, bounds)       # bad_view off the grammar
  v    := project(src, d, bounds)                 # exact rationals, half to even; bad_view on NaN, inf, out of bounds
  if L and sha256(v) != L:      fail(root_mismatch)
  if R and sha256(web) != R:    fail(root_mismatch)
  if exact_decode(web).shape != v.shape: fail(shape_mismatch)
  print desc, sha256(desc), sha256(v), root, bytes, psnr(exact_decode(web), v)
```

Write a negative bound as `--bounds=-1,1` so it is not read as a flag.

## Check

For every entry in `web.json` `views`, run `check` with its descriptor's bounds, `--root` and `--levels`, and confirm the printed view id and PSNR match (V1). `python -m unittest tests.test_project` runs this and V2–V4.

## Falsification

- Two runs of `grid` on one source and descriptor write different bytes.
- `check` passes a web whose root differs from `--root`, or a source with a NaN.

## Licence

MIT, see `LICENSE`.
