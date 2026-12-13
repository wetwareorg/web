"""Reference declared views: a pinned numeric tensor projected onto a uint8 grid that a web holds (contract §21).

Needs only Python 3.10+, numpy and `ref/web.py`. A view is lossy by declaration: its descriptor names the source shape,
the channel count, the bounds and the quantization rule, and every level is computed in exact rational arithmetic and
rounded half to even, so a view is the same bytes on every machine. The web fitted to a view is an ordinary `web1`;
neither the view nor its web is ever read back as the source tensor.
"""

import argparse
import hashlib
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import web  # noqa: E402

TAG = "project-view/1"
QUANT = "half-even"
DECIMAL = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]*[1-9])?")
FIT = {"hidden": 32, "omega0": 30, "steps": 3000, "seed": 0}


def bad(msg):
    return web.Refusal("bad_view", msg)


def load(path):
    """A numeric tensor from an `.npy` file, never unpickled."""
    try:
        a = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError) as err:
        raise bad(f"not an npy tensor: {err}") from err
    if not isinstance(a, np.ndarray):
        raise bad("not an npy tensor")
    return a


def grid_of(shape, d):
    """The grid a view of `shape` with `d` channels lies on: rank 1-3, each axis 2-65535 (§2)."""
    if d not in (1, 3):
        raise bad(f"d={d}, needs 1 or 3")
    if d == 3 and (not shape or shape[-1] != 3):
        raise bad(f"d=3 needs a last axis of 3, not {shape}")
    grid = tuple(shape[:-1]) if d == 3 else tuple(shape)
    if not 1 <= len(grid) <= 3 or not all(2 <= n <= 65535 for n in grid):
        raise bad(f"grid {grid}: rank 1-3, each axis 2-65535")
    return grid


def parse_bounds(spec):
    """'minmax', 'maxmin', or 'A,B' in canonical decimals with A != B: the values that map to levels 0 and 255.

    Returns None for minmax, "maxmin" for maxmin, else (A, B) as exact rationals; A > B declares an inverted view.
    """
    if spec in ("minmax", "maxmin"):
        return None if spec == "minmax" else spec
    parts = spec.split(",")
    if len(parts) != 2 or not all(DECIMAL.fullmatch(p) and p != "-0" for p in parts):
        raise bad(f"bounds {spec!r}: 'minmax', 'maxmin' or A,B in canonical decimals")
    a, b = Fraction(parts[0]), Fraction(parts[1])
    if a == b:
        raise bad(f"bounds {spec}: A and B must differ")
    return a, b


def descriptor(shape, d=1, bounds="minmax"):
    """The view's declaration, one ASCII line; its sha256 is the view id."""
    grid_of(tuple(shape), d)
    parse_bounds(bounds)
    return f"{TAG} shape={'x'.join(map(str, shape))} d={d} bounds={bounds} quant={QUANT}"


def view_id(desc):
    return hashlib.sha256(desc.encode("ascii")).hexdigest()


def exact(a):
    """Every element as an exact rational; refuses a tensor that is not finite real numbers."""
    a = np.asarray(a)
    if a.dtype.kind not in "fiu":
        raise bad(f"dtype {a.dtype}: needs integer or floating point")
    if a.dtype.kind == "f" and not np.isfinite(a).all():
        raise bad("NaN or infinite value")
    return [Fraction(int(x)) for x in a.ravel()] if a.dtype.kind in "iu" else [Fraction(*x.as_integer_ratio()) for x in a.ravel()]


def project(a, d=1, bounds="minmax"):
    """The view of `a`: grid + (d,) uint8, level = round_half_even(255 (x - A) / (B - A)), x between A and B."""
    a = np.asarray(a)
    grid = grid_of(a.shape, d)
    xs = exact(a)
    b = parse_bounds(bounds)
    if b is None or b == "maxmin":
        lo, hi = min(xs), max(xs)
        if lo == hi:
            raise bad(f"{bounds} of a constant tensor")
        b = (lo, hi) if b is None else (hi, lo)
    elif not all(min(b) <= x <= max(b) for x in xs):
        raise bad(f"a value lies outside bounds {bounds}")
    a0, span = b[0], b[1] - b[0]
    return np.array([round((x - a0) * 255 / span) for x in xs], np.uint8).reshape(grid + (d,))


def levels_root(grid):
    """sha256 of the view's levels, uint8 row-major over grid + (d,)."""
    return hashlib.sha256(np.ascontiguousarray(grid, np.uint8).tobytes()).hexdigest()


def project_world_state(tmap_blob, *, d=1, bounds="minmax", channel_indices=None):
    """Deterministically project an exact `world-state` tmap1 into a declared lossy observation view (`exact: False`, K3).

    Refuses any non-`world-state` input (including lossy `web1` blobs) so a view is never read back as `z_t`.
    """
    import tensor  # noqa: E402

    ws = tensor.to_world_state(tmap_blob)
    z = ws["z"]
    q_scale = ws["q_scale"]
    if channel_indices is not None:
        idx = tuple(channel_indices)
        if not idx or z.ndim < 2 or any(isinstance(i, bool) or not isinstance(i, int) or not (0 <= i < z.shape[-1]) for i in idx):
            raise bad(f"invalid channel_indices {channel_indices!r} for shape {z.shape}")
        z_sel = z[..., list(idx)]
        if d == 1 and len(idx) == 1:
            z_sel = z_sel[..., 0]
    else:
        z_sel = z
        if d == 1 and z_sel.ndim >= 2 and z_sel.shape[-1] == 1:
            z_sel = z_sel[..., 0]

    grid = grid_of(z_sel.shape, d)
    if q_scale > 0:
        denom = 1 << q_scale
        xs = [Fraction(int(x), denom) for x in z_sel.ravel()]
    else:
        xs = exact(z_sel)
    b = parse_bounds(bounds)
    if b is None or b == "maxmin":
        lo, hi = min(xs), max(xs)
        if lo == hi:
            raise bad(f"{bounds} of a constant tensor")
        b = (lo, hi) if b is None else (hi, lo)
    elif not all(min(b) <= x <= max(b) for x in xs):
        raise bad(f"a value lies outside bounds {bounds}")
    a0, span = b[0], b[1] - b[0]
    levels = np.array([round((x - a0) * 255 / span) for x in xs], np.uint8).reshape(grid + (d,))
    desc = descriptor(z_sel.shape, d=d, bounds=bounds)
    return {
        "exact": False,
        "source_kind": ws["kind"],
        "source_root": ws["root"],
        "step": ws["step"],
        "descriptor": desc,
        "view_id": view_id(desc),
        "levels_root": levels_root(levels),
        "grid": levels,
    }


def encode(grid, hidden=FIT["hidden"], omega0=FIT["omega0"], steps=FIT["steps"], seed=FIT["seed"]):
    """One valid fit of a web to a view (`web.encode`); not normative, the committed bytes are."""
    return web.encode(grid, hidden=hidden, omega0=omega0, steps=steps, seed=seed)


def check(blob, grid, root=None, min_psnr=None):
    """(root, bytes, PSNR of exact_decode against the view), after refusing a web that is not of this view."""
    r = web.root(blob)
    if root and r != root:
        raise web.Refusal("root_mismatch", f"web is {r}")
    web.unpack(blob)
    out = web.exact_decode(blob)
    if out.shape != grid.shape:
        raise web.Refusal("shape_mismatch", f"web decodes to {out.shape}, view is {grid.shape}")
    p = web.psnr(out, grid)
    if min_psnr is not None and p < min_psnr:
        raise web.Refusal("below_fidelity", f"{p:.4f} dB")
    return r, len(blob), round(p, 2)


def write(path, data):
    if Path(path).exists():
        raise web.Refusal("exists", path)
    with open(path, "xb") as f:
        f.write(data)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="project", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = {}
    for name, hl in [("grid", "write a tensor's view as a uint8 .npy grid; print the view id and levels root"),
                     ("encode", "fit a web to a tensor's view; print the view id, levels root, web root, bytes and PSNR"),
                     ("check", "check a web against a tensor's view; print the view id, levels root, web root, bytes and PSNR")]:
        p = ps[name] = sub.add_parser(name, help=hl)
        p.add_argument("src", help="the source tensor, .npy")
        p.add_argument("--d", type=int, default=1, choices=(1, 3), help="channels: 3 reads the last axis as channels")
        p.add_argument("--bounds", default="minmax", help="'minmax', 'maxmin' or A,B in canonical decimals: the values at levels 0 and 255")
    ps["grid"].add_argument("out")
    ps["encode"].add_argument("out")
    for k, v in FIT.items():
        ps["encode"].add_argument(f"--{k}", type=int, default=v)
    ps["check"].add_argument("web")
    ps["check"].add_argument("--root")
    ps["check"].add_argument("--levels")
    ps["check"].add_argument("--min-psnr", type=float)
    a = ap.parse_args(argv)
    try:
        src = load(a.src)
        desc = descriptor(src.shape, a.d, a.bounds)
        grid = project(src, a.d, a.bounds)
        lr = levels_root(grid)
        if a.cmd == "check" and a.levels and lr != a.levels:
            raise web.Refusal("root_mismatch", f"view levels are {lr}")
        print(desc)
        print("view", view_id(desc))
        print("levels", lr)
        if a.cmd == "grid":
            if Path(a.out).exists():
                raise web.Refusal("exists", a.out)
            with open(a.out, "xb") as f:
                np.save(f, grid, allow_pickle=False)
            return 0
        if a.cmd == "encode":
            blob = encode(grid, a.hidden, a.omega0, a.steps, a.seed)
            write(a.out, blob)
        else:
            blob = Path(a.web).read_bytes()
        r, n, q = check(blob, grid, getattr(a, "root", None), getattr(a, "min_psnr", None))
        print("web1", r, n, f"{q:.2f}")
    except (web.Refusal, UnicodeDecodeError) as err:
        print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
