"""Reference `trace1`: shallow webs as Type 1 reasoning steps, deep nets as Type 2 reasoning traces (contract §19).

Needs only Python 3.10+, numpy, `ref/web.py`, `ref/deep.py`, `ref/compose.py` and `ref/loop.py`. A Type 1 step is
one shallow web applied once to the interface before it (a §16 stage): a fast, typed judgement, committed by its own
hash and scored against a target. A Type 2 trace is the induction over those steps (a §16 deep net). Every step is
committed; the trace is committed only if the steps after the first are a recalled K-line (§17) and every one of them
raised utility. A fixed critic recomputes every utility and every verdict; nothing the generator claims is read.
Every step is also a text picture of its interface and a diff against the target, so a trace reads as a pseudovisual
chain of thought over webs (§12).
"""

import argparse
import hashlib
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compose  # noqa: E402
import deep  # noqa: E402
import loop  # noqa: E402
import web  # noqa: E402

TAG = b"trace1"
STEP_TAG = b"step1"
SIZE = compose.VIEW_SIZE  # every view in a trace is SIZE x SIZE cells
CRITIC = compose.program("psnr-2dp")  # the default critic; compose.CRITICS is the closed registry
CRITIC_ID = compose.DEFAULT_CRITIC
REFUSALS = ("not_kline", "no_gain")
H64 = r"[0-9a-f]{64}"
U = r"(?:none|inf|\d+\.\d\d)"
HEADER = re.compile(rf"%trace1 steps=([1-9][0-9]?) grid=([1-9][0-9]*(?:x[1-9][0-9]*){{0,2}}) target=({H64}) critic=({H64})")
STEP = re.compile(rf"%step (0|[1-9][0-9]?) web=({H64}) in=({H64}) out=({H64}) d=([1-4]) utility=({U}) id=({H64})")
COMMIT = re.compile(rf"%trace (?:({H64}) kline=({H64})|none refused:({'|'.join(REFUSALS)}))")


def h(*parts):
    return hashlib.sha256(b"".join(parts)).digest()


def grid_root(grid):
    """in_0: what the first step reads is its own grid, named by sha256(ascii("grid=" R "x" C))."""
    return hashlib.sha256(("grid=" + "x".join(map(str, grid))).encode("ascii")).hexdigest()


def step_id(w, i, o):
    """s = sha256("step1" || web root || in root || out root), raw 32-byte values: one committed Type 1 step."""
    return h(STEP_TAG, bytes.fromhex(w), bytes.fromhex(i), bytes.fromhex(o)).hex()


def chain(target, ids):
    """r_0 = sha256("trace1" || target root); r_(i+1) = sha256(r_i || s_i); the head is r_n."""
    rs = [h(TAG, bytes.fromhex(target))]
    for s in ids:
        rs.append(h(rs[-1], bytes.fromhex(s)))
    return [r.hex() for r in rs]


# --- views -----------------------------------------------------------------------------------


def cells(levels, size=SIZE):
    """An interface as size x size block-mean levels of its channel mean, 0-255, in integers."""
    a = np.asarray(levels, np.int64)
    if a.ndim != 3:
        raise web.Refusal("shape_mismatch", f"a view needs a rank-2 grid, not {a.shape[:-1]}")
    rows, cols = a.shape[:2]
    if not 1 <= size <= min(rows, cols, 64):
        raise web.Refusal("bad_trace", f"size {size}")
    lum = a.sum(2) // a.shape[2]
    rb = [r * rows // size for r in range(size + 1)]
    cb = [c * cols // size for c in range(size + 1)]
    return [[int(lum[rb[r] : rb[r + 1], cb[c] : cb[c + 1]].sum() // ((rb[r + 1] - rb[r]) * (cb[c + 1] - cb[c]))) for c in range(size)] for r in range(size)]


def picture(cs):
    return loop.frame(["".join(loop.VIEW_RAMP[v * len(loop.VIEW_RAMP) // 256] for v in row) for row in cs])


def diff(cs, want):
    """Per cell: '=' as the target, '+' brighter, '-' darker; and the number of cells off."""
    rows = ["".join(loop.DIFF["same"] if y == x else loop.DIFF["brighter"] if y > x else loop.DIFF["darker"] for x, y in zip(rw, rc)) for rw, rc in zip(want, cs)]
    return loop.frame(rows), sum(x != y for rw, rc in zip(want, cs) for x, y in zip(rw, rc))


# --- the critic ------------------------------------------------------------------------------


def steps(blobs, target, critic=CRITIC_ID):
    """[(web root, in root, out root, d, utility, step id, levels)] per step, every value recomputed."""
    outs = deep.compose(blobs)
    ins = [grid_root(web.unpack(blobs[0])["grid"])] + [deep.out_root(o) for o in outs[:-1]]
    rows = []
    for b, i, o in zip(blobs, ins, outs):
        w, out = web.root(b), deep.out_root(o)
        rows.append((w, i, out, int(o.shape[-1]), compose.utility(o, target, critic), step_id(w, i, out), o))
    return rows


def judge(blobs, utilities, klines, critic=CRITIC_ID):
    """The Type 2 commit rule: (head source, refusal). The steps after the first must each raise utility (no_gain)
    and must be the stages of a recalled K-line (not_kline). `klines` are recall witnesses [(kline1 text, uses)],
    `uses` as `compose.verify` takes them: every K-line naming these steps must replay here, whatever its order.
    Only a K-line scored by the trace's own critic counts."""
    if len(blobs) < 2 or not compose.supports(utilities):
        return None, "no_gain"
    want = compose.head(blobs[1:])
    named = [(text, uses) for text, uses in klines if compose.check_head(text) == want and compose.critic_of(text) == critic]
    for text, uses in named:
        compose.verify(text, blobs[1:], uses)
    if any(compose.recalled(text) for text, _ in named):
        return want, None
    return None, "not_kline"


def record(blobs, target, klines=(), critic=CRITIC_ID):
    """The trace1 text: header, the target's picture, one committed block per step, then the commit line."""
    compose.known(critic)
    if not 1 <= len(blobs) <= deep.MAX_STAGES:
        raise web.Refusal("bad_stage", f"{len(blobs)} stages, 1-{deep.MAX_STAGES}")
    target = np.ascontiguousarray(target, np.uint8)
    grid = web.unpack(blobs[0])["grid"]
    if target.shape[:-1] != grid:
        raise web.Refusal("shape_mismatch", f"target grid {target.shape[:-1]}, steps on {grid}")
    t = hashlib.sha256(target.tobytes()).hexdigest()
    rows = steps(blobs, target, critic)
    want = cells(target)
    lines = [f"%trace1 steps={len(rows)} grid={'x'.join(map(str, grid))} target={t} critic={critic}", f"%target size={SIZE}"]
    lines += picture(want)
    for n, (w, i, o, d, u, s, lv) in enumerate(rows):
        cs = cells(lv)
        frame, changed = diff(cs, want)
        lines.append(f"%step {n} web={w} in={i} out={o} d={d} utility={compose.fmt(u)} id={s}")
        lines.append(f"%view size={SIZE}")
        lines += picture(cs)
        lines.append(f"%diff changed={changed}/{SIZE * SIZE}")
        lines += frame
    kline, refusal = judge(blobs, [u for *_, u, _, _ in rows], klines, critic)
    if refusal:
        lines.append(f"%trace none refused:{refusal}")
    else:
        lines.append(f"%trace {chain(t, [r[5] for r in rows])[-1]} kline={kline}")
    return "\n".join(lines) + "\n"


def parse(text):
    """trace1 text -> (target root, [(web, in, out, d, utility, id)], (head, kline) or refusal), or bad_trace."""
    if not text.endswith("\n") or "\r" in text:
        raise web.Refusal("bad_trace", "lines must end with LF")
    lines = text[:-1].split("\n")
    m = HEADER.fullmatch(lines[0])
    n = int(m[1]) if m else 0
    per = 1 + (1 + SIZE + 2) + 1 + (SIZE + 2)
    if m:
        compose.known(m[4])
    if (
        not m
        or not 1 <= n <= deep.MAX_STAGES
        or len(lines) != 2 + SIZE + 2 + n * per + 1
        or lines[1] != f"%target size={SIZE}"
    ):
        raise web.Refusal("bad_trace", "header, critic, step count or target line")
    out = []
    for i in range(n):
        at = 2 + SIZE + 2 + i * per
        s = STEP.fullmatch(lines[at])
        if not s or s[1] != str(i) or lines[at + 1] != f"%view size={SIZE}" or not lines[at + SIZE + 4].startswith("%diff changed="):
            raise web.Refusal("bad_trace", f"step {i}")
        out.append((s[2], s[3], s[4], int(s[5]), compose.unfmt(s[6]), s[7]))
    c = COMMIT.fullmatch(lines[-1])
    if not c:
        raise web.Refusal("bad_trace", "commit line")
    return m[3], out, ((c[1], c[2]) if c[1] else c[3])


def critic_of(text):
    """The critic id a trace1 record names, after parsing it."""
    parse(text)
    return HEADER.fullmatch(text.split("\n", 1)[0])[4]


def head(text):
    """The committed head after checking every step id and the chain (no webs needed); None if refused."""
    t, rows, commit = parse(text)
    grid = tuple(int(x) for x in HEADER.fullmatch(text.split("\n", 1)[0])[2].split("x"))
    if rows[0][1] != grid_root(grid):
        raise web.Refusal("bad_trace", "step 0 does not start from grid root")
    for i, (w, a, o, _, _, s) in enumerate(rows):
        if step_id(w, a, o) != s:
            raise web.Refusal("bad_head", f"step {i} id is {step_id(w, a, o)}")
        if i and a != rows[i - 1][2]:
            raise web.Refusal("bad_trace", f"step {i} does not read step {i - 1}")
    if isinstance(commit, str):
        return None
    if len(rows) < 2 or not compose.supports([r[4] for r in rows]):
        raise web.Refusal("bad_head", "committed trace requires >= 2 steps with strictly rising utility")
    want = chain(t, [r[5] for r in rows])[-1]
    if commit[0] != want:
        raise web.Refusal("bad_head", f"head is {want}")
    if commit[1] != compose.chain([r[0] for r in rows[1:]])[-1]:
        raise web.Refusal("bad_head", "kline is not the K-line head of steps 1..n")
    return want


def verify(text, blobs, target, klines=()):
    """Replay every step and the commit rule; return the head, or None for a trace committed as refused."""
    hd = head(text)
    _, rows, _ = parse(text)
    if len(rows) != len(blobs):
        raise web.Refusal("bad_stage", f"{len(rows)} steps named, {len(blobs)} webs given")
    for i, (r, b) in enumerate(zip(rows, blobs)):
        if web.root(b) != r[0]:
            raise web.Refusal("root_mismatch", f"step {i} is {web.root(b)}")
    replay = record(blobs, target, klines, critic_of(text))
    if replay != text:
        bad = next(i for i, (x, y) in enumerate(zip(text.split("\n"), replay.split("\n"))) if x != y)
        raise web.Refusal("mismatch", f"line {bad} does not replay")
    return hd


def main(argv=None):
    ap = argparse.ArgumentParser(prog="trace", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, hl in [("run", "write the trace1 record of webs, first step first, toward a target"),
                     ("verify", "replay a trace1 record; print its head, or the refusal it was committed with")]:
        p = sub.add_parser(name, help=hl)
        p.add_argument("trace")
        p.add_argument("png", help="the target: an RGB PNG whose BT.601 luma is the target, or a uint8 .npy grid")
        p.add_argument("webs", nargs="+")
        p.add_argument("--kline", nargs="+", action="append", default=[], metavar="KLINE TARGET WEB",
                       help="a kline1 record the critic may recall, then each of its uses: its target (PNG or .npy) and its input webs, comma-separated")
    sub.choices["run"].add_argument("--critic", default="psnr-2dp", help="the pinned critic")
    sub.add_parser("head", help="check step ids and the chain only, without the webs").add_argument("trace")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "head":
            text = Path(a.trace).read_bytes().decode("ascii")
            hd = head(text)
            print(hd if hd else "refused:" + parse(text)[2])
            return 0
        critic = compose.critic_id(a.critic) if a.cmd == "run" else None
        blobs = [Path(p).read_bytes() for p in a.webs]
        target = compose.load_target(a.png)
        klines = []
        for k, *us in a.kline:
            if len(us) % 2:
                raise web.Refusal("bad_kline", f"{k}: uses come in TARGET WEB pairs")
            uses = [([Path(w).read_bytes() for w in ws.split(",")], compose.load_target(t)) for t, ws in zip(us[::2], us[1::2])]
            klines.append((Path(k).read_bytes().decode("ascii"), uses))
        if a.cmd == "run":
            text = record(blobs, target, klines, critic)
            compose.write(a.trace, text.encode("ascii"))
            hd = head(text)
        else:
            text = Path(a.trace).read_bytes().decode("ascii")
            hd = verify(text, blobs, target, klines)
        print(hd if hd else "refused:" + parse(text)[2])
    except (web.Refusal, UnicodeDecodeError, ValueError) as err:
        print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
