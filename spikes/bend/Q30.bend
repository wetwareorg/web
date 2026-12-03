# Non-normative. Signed intermediates are two's complement in two U32 words.
import Base

type Wide is Data:
  W{lo: U32, hi: U32}

def bit(b: Bool) -> U32:
  match b:
    case False{}:
      0
    case True{}:
      1

def low(w: Wide) -> U32:
  match w:
    case W{l, _}:
      l

def high(w: Wide) -> U32:
  match w:
    case W{_, h}:
      h

def signed(+x: U32) -> Wide:
  W{x, (0 - (x >> 31n) : U32)}

def negate(+w: Wide) -> Wide:
  W{(0 - low(w) : U32), (U32.not(high(w)) + bit(U32.is_zero(low(w))) : U32)}

def add(+a: Wide, +b: Wide) -> Wide:
  +l = (low(a) + low(b) : U32)
  W{l, (high(a) + high(b) + bit((l < low(a) : U32)) : U32)}

def sar24(+a: Wide) -> Wide:
  +h = high(a)
  W{((low(a) >> 24n) .|. (h << 8n) : U32),
    ((h >> 24n) .|. ((0 - (h >> 31n)) << 8n) : U32)}

def umul(+a: U32, +b: U32) -> Wide:
  +al = (a .&. 65535 : U32)
  +ah = (a >> 16n : U32)
  +bl = (b .&. 65535 : U32)
  +bh = (b >> 16n : U32)
  +p = (al * bl : U32)
  +q = (ah * bl + (p >> 16n) : U32)
  +r = (al * bh + (q .&. 65535) : U32)
  W{((p .&. 65535) .|. (r << 16n) : U32), (ah * bh + (q >> 16n) + (r >> 16n) : U32)}

# Signed x times unsigned y, reduced mod 2^64.
def smul(+x: U32, +y: U32) -> Wide:
  +p = umul(x, y)
  W{low(p), (high(p) - ((0 - (x >> 31n)) .&. y) : U32)}

def mul_signed(+x: U32, +y: U32) -> Wide:
  +p = smul(x, y)
  W{low(p), (high(p) - ((0 - (y >> 31n)) .&. x) : U32)}

def scale(+a: Wide, +n: U32) -> Wide:
  +p = umul(low(a), n)
  W{low(p), (high(p) + high(a) * n : U32)}

def bias(+hi: U32, +lo: U32) -> Wide:
  +scaled = scale(signed(hi), 1073741824)
  add(scaled, W{(lo << 6n : U32), 0})

# Upper half of (a * TURN) mod 2^128, TURN = 0xa2f9836e4e441529fc2757d2.
def phase_mag(+a: Wide) -> Wide:
  +x = low(a)
  +y = high(a)
  +p0 = umul(x, 4230436818)
  +p1 = umul(x, 1313084713)
  +p2 = umul(y, 4230436818)
  +p12 = add(p1, p2)
  +mid = add(p12, W{high(p0), 0})
  # p1 + p2 + high(p0) can carry out of the two-word temporary.
  +c0 = bit((high(p12) < high(p1) : U32))
  +c1 = bit((high(mid) < high(p12) : U32))
  +r = add(add(umul(x, 2734261102), umul(y, 1313084713)), W{high(mid), (c0 + c1 : U32)})
  W{low(r), (high(r) + y * 2734261102 : U32)}

def phase_sign(z: Wide, nonnegative: Bool) -> Wide:
  match nonnegative:
    case True{}:
      phase_mag(z)
    case False{}:
      negate(phase_mag(negate(z)))

def phase(+z: Wide) -> Wide:
  phase_sign(z, (high(z) < 2147483648 : U32))

def interp(+a: U32, b: U32, fraction: U32) -> U32:
  (a + high(smul((b - a : U32), fraction)) : U32)

def round_wide(+n: Wide) -> U32:
  +q = ((high(n) << 1n) .|. (low(n) >> 31n) : U32)
  +r = (low(n) .&. 2147483647 : U32)
  (q + bit((r > 1073741824 : U32) || (U32.is_eq(r, 1073741824) && U32.is_eq((q .&. 1 : U32), 1))) : U32)

def round_z(z: Wide) -> U32:
  round_wide(scale(add(z, W{1073741824, 0}), 255))

def level_branch(z: Wide, below: Bool, above: Bool) -> U32:
  match below above:
    case False{} False{}:
      round_z(z)
    case True{} _:
      0
    case False{} True{}:
      255

def unclamped_level(+z: Wide) -> U32:
  +h = high(z)
  +l = low(z)
  +neg = (h >= 2147483648 : U32)
  +below = neg && Bool.not(U32.is_eq(h, 4294967295) && (l > 3221225472 : U32))
  +above = Bool.not(neg || (U32.is_zero(h) && (l < 1073741824 : U32)))
  level_branch(z, below, above)

def clip_branch(x: U32, fits: Bool) -> U32:
  match fits:
    case True{}:
      x
    case False{}:
      255

def clip(+x: U32) -> U32:
  clip_branch(x, (x < 256 : U32))

def level(z: Wide) -> U32:
  clip(unclamped_level(z))
