"""Reference encoder/decoder for `web` files: static media stored as a 2-hidden-layer sine network.

Needs only Python 3.10+ and numpy. The decoder is normative (docs/follow-agent-contract.md §3);
the encoder is one way to fit weights and is not required to be reproducible.
"""

import argparse
import functools
import hashlib
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

MAGIC = b"web1"
ACT_SINE = 1
DTYPE_F16 = 1
MAX_BYTES = 64 * 1024
DECODE_ROWS = 4096  # grid points per forward pass, bounding decode memory
EXACT_Q = 30  # exact decode: positions, activations and outputs are integers scaled by 2^30
WEIGHT_Q = 24  # every binary16 value times 2^24 is an integer below 2^40
SINE_BITS = 16  # the sine table has 2^16 steps per turn, interpolated linearly
PI = 314159265358979323846264338327950288419716939937510582097494459  # pi * 10^62, truncated
PI_SCALE = 10**62
TURN = (2**98 * PI_SCALE + PI) // (2 * PI)  # round(2^98 / (2 pi)): radians in Q30 -> turns in Q64


class Refusal(Exception):
    """A web or media file that the contract refuses; `code` is the refusal code."""

    def __init__(self, code, detail=""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


# --- PNG (8-bit, non-interlaced, gray / RGB / RGBA) -------------------------------------------


def read_png(path):
    try:
        return _read_png(Path(path).read_bytes())
    except (struct.error, zlib.error, ValueError, IndexError) as err:
        raise Refusal("bad_media", f"damaged PNG ({err})")


def _read_png(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise Refusal("bad_media", "not a PNG")
    pos, idat, ihdr, end = 8, b"", None, False
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos : pos + 4])
        kind, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + n]
        (crc,) = struct.unpack(">I", data[pos + 8 + n : pos + 12 + n])
        if zlib.crc32(kind + body) != crc:
            raise Refusal("bad_media", f"bad CRC in {kind!r}")
        pos += 12 + n
        if kind == b"IHDR":
            if ihdr is not None or len(body) != 13:
                raise Refusal("bad_media", "duplicate or malformed IHDR")
            ihdr = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            if ihdr is None:
                raise Refusal("bad_media", "IDAT before IHDR")
            idat += body
        elif kind == b"IEND":
            end = True
            break
    if ihdr is None or not end:
        raise Refusal("bad_media", "missing IHDR or IEND")
    w, h, depth, ctype, comp, flt, interlace = ihdr
    channels = {0: 1, 2: 3, 6: 4}.get(ctype)
    if w == 0 or h == 0 or depth != 8 or channels is None or comp != 0 or flt != 0 or interlace != 0:
        raise Refusal("bad_media", "only non-empty 8-bit non-interlaced gray, RGB or RGBA")
    stride = w * channels
    expected_raw = h * (stride + 1)
    if expected_raw > 64 * 1024 * 1024:
        raise Refusal("bad_media", "decoded PNG exceeds safety bound")
    try:
        dec = zlib.decompressobj()
        raw = dec.decompress(idat, expected_raw + 1)
        if not dec.eof or dec.unconsumed_tail or len(raw) != expected_raw:
            raise Refusal("bad_media", "pixel data has the wrong length")
    except zlib.error as err:
        raise Refusal("bad_media", f"invalid zlib stream: {err}") from err
    out = np.zeros((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = np.frombuffer(raw, np.uint8, stride, y * (stride + 1) + 1).astype(np.int32)
        if f == 0:
            cur = line
        elif f == 2:
            cur = (line + prev) & 255
        else:
            cur = np.zeros(stride, dtype=np.int32)
            for i in range(stride):
                a = cur[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                if f == 1:
                    p = a
                elif f == 3:
                    p = (a + b) >> 1
                elif f == 4:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    p = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                else:
                    raise Refusal("bad_media", f"filter {f}")
                cur[i] = (line[i] + p) & 255
        out[y] = cur
        prev = cur
    img = out.reshape(h, w, channels)
    return img[:, :, :3] if channels == 4 else img


def write_png(path, img):
    img = np.ascontiguousarray(img, dtype=np.uint8)
    if img.ndim == 2:
        img = img[:, :, None]
    h, w, c = img.shape
    ctype = {1: 0, 3: 2}[c]
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def shrink(img, factor):
    """Box-mean downsample by an integer factor, rounding half to even."""
    h, w, c = img.shape
    if factor < 1 or h % factor or w % factor:
        raise Refusal("bad_media", "size is not a multiple of the factor")
    blocks = img.reshape(h // factor, factor, w // factor, factor, c).astype(np.float64)
    return np.rint(blocks.mean(axis=(1, 3))).astype(np.uint8)


# --- web format -----------------------------------------------------------------------------


def shapes(d_in, d_out, hidden):
    return [(d_in, hidden), (hidden,), (hidden, hidden), (hidden,), (hidden, d_out), (d_out,)]


def pack(grid, d_out, hidden, omega0, params):
    """Serialize a web to its canonical bytes. `params` is [W1, b1, W2, b2, W3, b3]."""
    try:
        head = MAGIC + struct.pack("<BHB", ACT_SINE, omega0, len(grid))
        head += struct.pack("<" + "H" * len(grid), *grid) + struct.pack("<BHB", d_out, hidden, DTYPE_F16)
    except struct.error:
        raise Refusal("bad_header", "field out of range")
    expected_shapes = shapes(len(grid), d_out, hidden)
    if len(params) != len(expected_shapes):
        raise Refusal("bad_weight", f"expected {len(expected_shapes)} parameter tensors, got {len(params)}")
    body = b""
    for p, s in zip(params, expected_shapes, strict=True):
        try:
            with np.errstate(over="ignore"):
                q = np.asarray(p, dtype=np.float64).reshape(s).astype("<f2")
        except ValueError as err:
            raise Refusal("bad_weight", f"parameter shape mismatch for {s}") from err
        q[q == 0] = 0  # drop negative zero
        if not np.all(np.isfinite(q)):
            raise Refusal("bad_weight", "weight overflows float16")
        body += q.tobytes()
    blob = head + body
    unpack(blob)
    return blob


def unpack(blob):
    """Parse canonical bytes, refusing anything that would not re-serialize to the same bytes."""
    if len(blob) > MAX_BYTES:
        raise Refusal("too_large", f"{len(blob)} bytes")
    try:
        if blob[:4] != MAGIC:
            raise Refusal("bad_magic")
        act, omega0, d_in = struct.unpack_from("<BHB", blob, 4)
        if act != ACT_SINE or not 1 <= omega0 <= 255 or d_in not in (1, 2, 3):
            raise Refusal("bad_header", "activation, omega0 or rank")
        grid = struct.unpack_from("<" + "H" * d_in, blob, 8)
        d_out, hidden, dtype = struct.unpack_from("<BHB", blob, 8 + 2 * d_in)
    except struct.error:
        raise Refusal("truncated")
    if min(grid) < 2 or d_out not in (1, 3) or not 1 <= hidden <= 256 or dtype != DTYPE_F16:
        raise Refusal("bad_header", "grid, channels, width or dtype")
    pos, params = 12 + 2 * d_in, []
    for s in shapes(d_in, d_out, hidden):
        n = int(np.prod(s))
        if pos + 2 * n > len(blob):
            raise Refusal("truncated")
        q = np.frombuffer(blob, "<f2", n, pos)
        if not np.all(np.isfinite(q)) or np.any(np.signbit(q) & (q == 0)):
            raise Refusal("bad_weight", "NaN, infinity or negative zero")
        params.append(q.astype(np.float64).reshape(s))
        pos += 2 * n
    if pos != len(blob):
        raise Refusal("trailing_bytes")
    return {"grid": tuple(grid), "d_out": d_out, "hidden": hidden, "omega0": omega0, "params": params}


def root(blob):
    return hashlib.sha256(blob).hexdigest()


# --- network --------------------------------------------------------------------------------


def coords(grid):
    axes = [np.linspace(-1.0, 1.0, n) for n in grid]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.stack([m.ravel() for m in mesh], axis=1)


def forward(x, params, omega0):
    W1, b1, W2, b2, W3, b3 = params
    h1 = np.sin(omega0 * (x @ W1 + b1))
    h2 = np.sin(h1 @ W2 + b2)
    return h2 @ W3 + b3


# --- exact decode (contract §3): integer arithmetic only, the same levels on every machine ----------


def _rdiv(a, b):
    """a / b for integers, rounded half to even."""
    q, r = divmod(a, b)
    return q + (2 * r > b or (2 * r == b and q % 2 == 1))


@functools.cache
def sine_table():
    """round(2^30 sin(2 pi k / 2^16)) for k = 0..2^16, from a Taylor series in integers (no floating point)."""
    n, p = 1 << SINE_BITS, 200
    quarter = []
    for k in range(n // 4 + 1):
        x = (2 * PI * k << p) // (PI_SCALE << SINE_BITS)
        s, term, j = 0, x, 1
        while term:
            s += term
            term = -term * x * x // (((j + 1) * (j + 2)) << (2 * p))
            j += 2
        quarter.append((s + (1 << (p - EXACT_Q - 1))) >> (p - EXACT_Q))
    out = []
    for k in range(n + 1):
        m = k % n
        v = quarter[m] if m <= n // 4 else quarter[n // 2 - m] if m <= n // 2 else -quarter[m - n // 2] if m <= 3 * n // 4 else -quarter[n - m]
        out.append(v)
    return np.array(out, np.int64)


def exact_axis(n):
    """The §3 axis of size n in Q30: round_half_even((2i - (n - 1)) 2^30 / (n - 1))."""
    return np.array([_rdiv((2 * i - (n - 1)) << EXACT_Q, n - 1) for i in range(n)], np.int64)


def exact_coords(grid):
    mesh = np.meshgrid(*[exact_axis(n) for n in grid], indexing="ij")
    return np.stack([m.ravel() for m in mesh], axis=1)


def exact_sin(z):
    """sin of Q30 radians, in Q30: turns = sign(z) * (floor(|z| TURN / 2^64) mod 2^64), then the table."""
    mask = (1 << 64) - 1
    a = np.abs(z).astype(object)
    ph = np.array(((a * TURN) >> 64) & mask, dtype=object)
    ph = np.where(z < 0, (-ph) & mask, ph).astype(np.uint64)
    idx = (ph >> np.uint64(64 - SINE_BITS)).astype(np.int64)
    frac = ((ph >> np.uint64(32 - SINE_BITS)) & np.uint64(0xFFFFFFFF)).astype(np.int64)
    t = sine_table()
    return t[idx] + (((t[idx + 1] - t[idx]) * frac) >> 32)


def exact_matmul(h, w):
    """round(h w / 2^24) for Q30 h and Q24 w, exactly in int64: w is split at bit 24 so no product overflows."""
    hi, lo = w >> WEIGHT_Q, w & ((1 << WEIGHT_Q) - 1)
    return h @ hi + ((h @ lo + (1 << (WEIGHT_Q - 1))) >> WEIGHT_Q)


def exact_levels(y):
    """round_half_even((y + 1) * 127.5) clipped to 0..255, for Q30 y."""
    n = (y + (1 << EXACT_Q)) * 255
    q, r, half = n >> (EXACT_Q + 1), n & ((1 << (EXACT_Q + 1)) - 1), 1 << EXACT_Q
    return np.clip(q + ((r > half) | ((r == half) & (q % 2 == 1))), 0, 255).astype(np.uint8)


def exact_forward_q30(x, params, omega0):
    """Q30 integer outputs of the 2-hidden-layer sine network at Q30 positions x."""
    W1, b1, W2, b2, W3, b3 = [(np.asarray(p, np.float64) * 2.0**WEIGHT_Q).astype(np.int64) for p in params]
    shift = EXACT_Q - WEIGHT_Q
    h1 = exact_sin(omega0 * (exact_matmul(x, W1) + (b1 << shift)))
    h2 = exact_sin(exact_matmul(h1, W2) + (b2 << shift))
    return exact_matmul(h2, W3) + (b3 << shift)


def exact_forward(x, params, omega0):
    """Levels of the network at Q30 positions x, in integer arithmetic only."""
    return exact_levels(exact_forward_q30(x, params, omega0))


# --- web2 decoupled-d_in kernel codec (draft-web2.md; web1 bytes & roots remain frozen) ------

MAGIC_WEB2 = b"web2"
ACT_RELU1 = 2
MAX_WEB2_DIN = 256
MAX_WEB2_HIDDEN = 256
MAX_WEB2_LAYERS = 8
MAX_WEB2_DOUT = 16


def exact_relu1(z):
    """clamp(z, 0, 1) in Q30 integers: min(max(0, z), 2^30)."""
    return np.clip(z, 0, 1 << EXACT_Q)


def _web2_shapes(d_in, d_out, hidden, layers):
    shapes = [(d_in, hidden), (hidden,)]
    for _ in range(layers - 1):
        shapes.extend([(hidden, hidden), (hidden,)])
    shapes.extend([(hidden, d_out), (d_out,)])
    return shapes


def pack_web2(grid, d_in, d_out, hidden, omega0, params, *, activation=ACT_SINE, layers=2):
    """Pack a `web2` decoupled-`d_in` kernel (binary16 weights, <= 65,536 B, exact Q30 safe)."""
    if activation not in (ACT_SINE, ACT_RELU1):
        raise Refusal("bad_header", f"activation {activation}")
    if not 1 <= layers <= MAX_WEB2_LAYERS:
        raise Refusal("bad_header", f"layers {layers}")
    if not 1 <= d_in <= MAX_WEB2_DIN:
        raise Refusal("bad_header", f"d_in {d_in}")
    if not 1 <= hidden <= MAX_WEB2_HIDDEN:
        raise Refusal("bad_header", f"hidden {hidden}")
    if not 1 <= d_out <= MAX_WEB2_DOUT:
        raise Refusal("bad_header", f"d_out {d_out}")
    if activation == ACT_RELU1 and omega0 != 1:
        raise Refusal("bad_header", f"relu1 requires omega0=1, got {omega0}")
    if not 1 <= omega0 <= 255:
        raise Refusal("bad_header", f"omega0 {omega0}")
    if not 1 <= len(grid) <= 3 or not all(2 <= n <= 65535 for n in grid):
        raise Refusal("bad_header", f"grid {grid}")
    shapes = _web2_shapes(d_in, d_out, hidden, layers)
    if len(params) != len(shapes):
        raise Refusal("bad_header", f"expected {len(shapes)} weight tensors, got {len(params)}")
    header = struct.pack(
        f"<4sBBBHHHB{len(grid)}HB",
        MAGIC_WEB2,
        activation,
        DTYPE_F16,
        layers,
        d_in,
        hidden,
        omega0,
        len(grid),
        *grid,
        d_out,
    )
    body = bytearray()
    for p, sh in zip(params, shapes):
        arr = np.asarray(p, dtype="<f2")
        if arr.shape != sh:
            raise Refusal("bad_header", f"weight shape {arr.shape}, expected {sh}")
        if not np.all(np.isfinite(arr)) or np.any(np.abs(arr.astype(np.float64)) >= 32768.0):
            raise Refusal("bad_weight", "non-finite or |w| >= 2^15")
        # Canonicalize -0.0 to +0.0
        arr = np.where(arr == 0, np.float16(0.0), arr).astype("<f2")
        body.extend(arr.tobytes())
    blob = header + bytes(body)
    if len(blob) > MAX_BYTES:
        raise Refusal("too_large", f"{len(blob)} bytes")
    return blob


def unpack_web2(blob):
    """Unpack and validate a canonical `web2` binary16 kernel."""
    blob = bytes(blob)
    if len(blob) > MAX_BYTES:
        raise Refusal("too_large", f"{len(blob)} bytes")
    if len(blob) < 15:
        raise Refusal("truncated", "header too short")
    if blob[:4] != MAGIC_WEB2:
        raise Refusal("bad_magic", "expected web2")
    activation, dtype, layers, d_in, hidden, omega0, r = struct.unpack("<BBBHHHB", blob[4:14])
    if activation not in (ACT_SINE, ACT_RELU1) or dtype != DTYPE_F16:
        raise Refusal("bad_header", f"activation={activation}, dtype={dtype}")
    if not (1 <= layers <= MAX_WEB2_LAYERS and 1 <= d_in <= MAX_WEB2_DIN and 1 <= hidden <= MAX_WEB2_HIDDEN):
        raise Refusal("bad_header", f"layers={layers}, d_in={d_in}, hidden={hidden}")
    if not (1 <= omega0 <= 255) or (activation == ACT_RELU1 and omega0 != 1):
        raise Refusal("bad_header", f"omega0={omega0}")
    if not 1 <= r <= 3:
        raise Refusal("bad_header", f"rank {r}")
    pos = 14 + 2 * r + 1
    if len(blob) < pos:
        raise Refusal("truncated", "grid truncated")
    grid = struct.unpack(f"<{r}H", blob[14 : 14 + 2 * r])
    d_out = blob[14 + 2 * r]
    if not all(n >= 2 for n in grid) or not 1 <= d_out <= MAX_WEB2_DOUT:
        raise Refusal("bad_header", f"grid={grid}, d_out={d_out}")
    shapes = _web2_shapes(d_in, d_out, hidden, layers)
    params = []
    for sh in shapes:
        nbytes = int(np.prod(sh)) * 2
        if pos + nbytes > len(blob):
            raise Refusal("truncated", "weights truncated")
        arr = np.frombuffer(blob, "<f2", int(np.prod(sh)), pos).reshape(sh)
        if not np.all(np.isfinite(arr)) or np.any(np.signbit(arr) & (arr == 0)) or np.any(np.abs(arr.astype(np.float64)) >= 32768.0):
            raise Refusal("bad_weight", "NaN, Inf, -0.0, or |w| >= 2^15")
        params.append(arr.copy())
        pos += nbytes
    if pos != len(blob):
        raise Refusal("trailing_bytes", f"{len(blob) - pos} trailing bytes")
    return {
        "magic": MAGIC_WEB2,
        "activation": activation,
        "dtype": dtype,
        "layers": layers,
        "d_in": d_in,
        "hidden": hidden,
        "omega0": omega0,
        "grid": grid,
        "d_out": d_out,
        "params": params,
    }


def exact_forward_web2_q30(x, w):
    """Exact Q30 integer forward pass for a `web2` kernel (`|x| <= 2^30`, every sum `< 2^63`)."""
    x = np.asarray(x, dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != w["d_in"]:
        raise Refusal("shape_mismatch", f"x width {x.shape}, kernel d_in={w['d_in']}")
    if x.size and (int(np.min(x)) < -(1 << EXACT_Q) or int(np.max(x)) > (1 << EXACT_Q)):
        raise Refusal("bad_weight", "input Q30 exceeds 2^30")
    act = exact_sin if w["activation"] == ACT_SINE else exact_relu1
    shift = EXACT_Q - WEIGHT_Q
    q_params = [(np.asarray(p, np.float64) * 2.0**WEIGHT_Q).astype(np.int64) for p in w["params"]]
    h = x
    for layer_idx in range(w["layers"]):
        W = q_params[2 * layer_idx]
        b = q_params[2 * layer_idx + 1]
        z = exact_matmul(h, W) + (b << shift)
        if layer_idx == 0 and w["activation"] == ACT_SINE:
            z = w["omega0"] * z
        h = act(z)
    W_out, b_out = q_params[-2], q_params[-1]
    return exact_matmul(h, W_out) + (b_out << shift)


def exact_forward_web2(x, w):
    """Exact Q30 integer forward pass quantized to uint8 levels."""
    return exact_levels(exact_forward_web2_q30(x, w))


@functools.lru_cache(maxsize=32)
def _exact_decode(blob):
    w = unpack(blob)
    x = exact_coords(w["grid"])
    out = np.empty((len(x), w["d_out"]), dtype=np.uint8)
    for i in range(0, len(x), DECODE_ROWS):
        out[i : i + DECODE_ROWS] = exact_forward(x[i : i + DECODE_ROWS], w["params"], w["omega0"])
    out = out.reshape(*w["grid"], w["d_out"])
    out.flags.writeable = False
    return out


def exact_decode(blob):
    """Expand a web into levels with integer arithmetic only: what every hashed view reads (§3, §12, §16, §17)."""
    return _exact_decode(bytes(blob)).copy()


def to_levels(y):
    return np.clip(np.rint((y + 1.0) * 127.5), 0, 255).astype(np.uint8)


def decode(blob):
    """Expand a web into media: uint8 array of shape grid + (channels,), computed in float64."""
    w = unpack(blob)
    x = coords(w["grid"])
    out = np.empty((len(x), w["d_out"]), dtype=np.uint8)
    for i in range(0, len(x), DECODE_ROWS):
        out[i : i + DECODE_ROWS] = to_levels(forward(x[i : i + DECODE_ROWS], w["params"], w["omega0"]))
    return out.reshape(*w["grid"], w["d_out"])


def encode(media, hidden=64, omega0=30, steps=10000, lr=1e-3, seed=0):
    """Fit a 2-hidden-layer sine network to `media` (uint8, grid + channels) and pack it."""
    media = np.asarray(media, dtype=np.uint8)
    grid, d_out = media.shape[:-1], media.shape[-1]
    d_in = len(grid)
    x = coords(grid).astype(np.float32)
    t = (media.reshape(-1, d_out).astype(np.float32) / 127.5) - 1.0
    rng = np.random.default_rng(seed)
    bound = np.sqrt(6.0 / hidden)
    params = [
        rng.uniform(-1.0 / d_in, 1.0 / d_in, (d_in, hidden)),
        rng.uniform(-1.0 / d_in, 1.0 / d_in, hidden),
        rng.uniform(-bound, bound, (hidden, hidden)),
        np.zeros(hidden),
        rng.uniform(-bound, bound, (hidden, d_out)),
        np.zeros(d_out),
    ]
    params = [p.astype(np.float32) for p in params]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    n = x.shape[0]
    for step in range(1, steps + 1):
        W1, b1, W2, b2, W3, b3 = params
        z1 = omega0 * (x @ W1 + b1)
        h1 = np.sin(z1)
        z2 = h1 @ W2 + b2
        h2 = np.sin(z2)
        y = h2 @ W3 + b3
        gy = 2.0 * (y - t) / (n * d_out)
        gW3, gb3 = h2.T @ gy, gy.sum(0)
        gz2 = (gy @ W3.T) * np.cos(z2)
        gW2, gb2 = h1.T @ gz2, gz2.sum(0)
        gz1 = (gz2 @ W2.T) * np.cos(z1) * omega0
        gW1, gb1 = x.T @ gz1, gz1.sum(0)
        grads = [gW1, gb1, gW2, gb2, gW3, gb3]
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            mh = m[i] / (1 - 0.9**step)
            vh = v[i] / (1 - 0.999**step)
            params[i] = params[i] - lr * mh / (np.sqrt(vh) + 1e-8)
    return pack(grid, d_out, hidden, omega0, params)


def psnr(a, b):
    mse = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0**2 / mse)


# --- CLI ------------------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(prog="web", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode", help="fit a web to a PNG")
    e.add_argument("png")
    e.add_argument("out")
    e.add_argument("--hidden", type=int, default=64)
    e.add_argument("--omega0", type=int, default=30)
    e.add_argument("--steps", type=int, default=10000)
    e.add_argument("--lr", type=float, default=1e-3)
    e.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("decode", help="expand a web to a PNG")
    d.add_argument("web")
    d.add_argument("out")
    d.add_argument("--exact", action="store_true", help="integer decode, the levels every hashed view reads")
    r = sub.add_parser("root", help="print the sha256 root of a web")
    r.add_argument("web")
    c = sub.add_parser("check", help="parse, decode and compare a web with its source PNG")
    c.add_argument("web")
    c.add_argument("png")
    c.add_argument("--min-psnr", type=float, default=0.0)
    c.add_argument("--root", help="refuse unless the web hashes to this root")
    s = sub.add_parser("shrink", help="box-mean downsample a PNG")
    s.add_argument("png")
    s.add_argument("out")
    s.add_argument("factor", type=int)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "encode":
            if Path(a.out).exists():
                raise Refusal("exists", f"{a.out}; a new fit is a new web, write it to a new path")
            blob = encode(read_png(a.png), a.hidden, a.omega0, a.steps, a.lr, a.seed)
            with open(a.out, "xb") as f:
                f.write(blob)
            print(root(blob), len(blob))
        elif a.cmd == "decode":
            blob = Path(a.web).read_bytes()
            write_png(a.out, exact_decode(blob) if a.exact else decode(blob))
        elif a.cmd == "root":
            print(root(Path(a.web).read_bytes()))
        elif a.cmd == "check":
            blob = Path(a.web).read_bytes()
            if a.root and root(blob) != a.root:
                raise Refusal("root_mismatch", root(blob))
            ref = read_png(a.png)
            out = decode(blob)
            if out.shape != ref.shape:
                raise Refusal("shape_mismatch", f"{out.shape} != {ref.shape}")
            q = psnr(out, ref)
            print(f"root {root(blob)} bytes {len(blob)} psnr {q:.2f}")
            if q < a.min_psnr:
                raise Refusal("below_fidelity", f"{q:.2f} < {a.min_psnr}")
        elif a.cmd == "shrink":
            write_png(a.out, shrink(read_png(a.png), a.factor))
    except Refusal as err:
        print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
