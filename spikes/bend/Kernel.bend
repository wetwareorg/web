# Non-normative. Input: reference Q30 axes/sine table and split Q24 weights.
import Base
import ./Q30.bend as Q

type Layout is Data:
  Layout{a: U32, b: U32, c: U32, nb: U32, nc: U32,
         rank: Nat, width: Nat, depth: Nat, channels: Nat, omega: U32,
         w1: U32, w2: U32, w3: U32}

def with2(-A: Type, -B: Type, -C: Type, p: A & B, f: A -> B -> C) -> C:
  (a, b) = p
  f(a, b)

def with3(-A: Type, -B: Type, -C: Type, -D: Type, p: A & B & C, f: A -> B -> C -> D) -> D:
  (a, b, c) = p
  f(a, b, c)

def read(-A: Type, mem: Array<U32>, i: U32, f: Array<U32> -> U32 -> A) -> A:
  with2(Array<U32>, U32, A, mem[i], f)

def sine(mem: Array<U32>, z: Q.Wide) -> Array<U32> & U32:
  +phase = Q.phase(z)
  +h = Q.high(phase)
  +i = (h >> 16n : U32)
  f = ((h << 16n) .|. (Q.low(phase) >> 16n) : U32)
  read(Array<U32> & U32, mem, i, ma => a =>
    read(Array<U32> & U32, ma, ((i + 1) .&. 65535 : U32), mb => b =>
      (mb, Q.interp(a, b, f))))

def dot(n: Nat, +i: U32, +j: U32, xs: Array<U32>, mem: Array<U32>,
        shi: Q.Wide, slo: Q.Wide) -> Array<U32> & Array<U32> & Q.Wide:
  match n:
    case 0n:
      read(Array<U32> & Array<U32> & Q.Wide, mem, j, m1 => hi =>
        read(Array<U32> & Array<U32> & Q.Wide, m1, (j + 1 : U32), m2 => lo =>
          (xs, m2, Q.add(Q.add(shi, Q.sar24(Q.add(slo, Q.W{8388608, 0}))), Q.bias(hi, lo)))))
    case 1n+k:
      read(Array<U32> & Array<U32> & Q.Wide, xs, i, ys => x0 =>
        read(Array<U32> & Array<U32> & Q.Wide, mem, j, m1 => hi =>
          read(Array<U32> & Array<U32> & Q.Wide, m1, (j + 1 : U32), m2 => lo =>
            (+x = x0;
             dot(k, (i + 1 : U32), (j + 2 : U32), ys, m2,
               Q.add(shi, Q.mul_signed(x, hi)), Q.add(slo, Q.smul(x, lo)))))))

def activate(mem: Array<U32>, z: Q.Wide, +omega: U32, is_sine: Bool) -> Array<U32> & U32:
  match is_sine:
    case True{}:
      sine(mem, Q.scale(z, omega))
    case False{}:
      (mem, Q.level(z))

def layer(n: Nat, +width: Nat, +j: U32, +i: U32, +omega: U32, +is_sine: Bool,
          xs: Array<U32>, ys: Array<U32>, mem: Array<U32>) -> Array<U32> & Array<U32>:
  match n:
    case 0n:
      (mem, ys)
    case 1n+k:
      with3(Array<U32>, Array<U32>, Q.Wide, Array<U32> & Array<U32>,
        dot(width, 0, j, xs, mem, Q.W{0, 0}, Q.W{0, 0}), xs1 => m1 => z =>
          with2(Array<U32>, U32, Array<U32> & Array<U32>, activate(m1, z, omega, is_sine), m2 => y =>
            (ys1 = ys[i] <- y;
             layer(k, width, (j + 2 * (U32.from_nat(width) + 1) : U32), (i + 1 : U32),
               omega, is_sine, xs1, ys1, m2))))

def coords(+i: U32, +a: U32, +b: U32, c: U32, +nb: U32, +nc: U32,
           mem: Array<U32>) -> Array<U32> & Array<U32>:
  +ib = (i / nc : U32)
  read(Array<U32> & Array<U32>, mem, (a + ib / nb : U32), m1 => x =>
    read(Array<U32> & Array<U32>, m1, (b + ib % nb : U32), m2 => y =>
      read(Array<U32> & Array<U32>, m2, (c + i % nc : U32), m3 => z =>
        (xs = [0 : U32*4n];
         x0 = xs[0] <- x;
         x1 = x0[1] <- y;
         (m3, x1[2] <- z)))))

def row(layout: Layout, i: U32, mem: Array<U32>) -> Array<U32> & Array<U32>:
  match layout:
    case Layout{a, b, c, nb, nc, rank, +width, +depth, channels, omega, w1, w2, w3}:
      with2(Array<U32>, Array<U32>, Array<U32> & Array<U32>,
        coords(i, a, b, c, nb, nc, mem), m0 => x =>
          with2(Array<U32>, Array<U32>, Array<U32> & Array<U32>,
            layer(width, rank, w1, 0, omega, True{}, x, [0 : U32^depth], m0), m1 => h1 =>
              with2(Array<U32>, Array<U32>, Array<U32> & Array<U32>,
                layer(width, width, w2, 0, 1, True{}, h1, [0 : U32^depth], m1), m2 => h2 =>
                  layer(channels, width, w3, 0, 1, False{}, h2, [0 : U32*4n], m2))))

def emit(n: Nat, ys: Array<U32>, acc: List<&2, U32>) -> List<&2, U32>:
  match n:
    case 0n:
      acc
    case 1n++k:
      read(List<&2, U32>, ys, U32.from_nat(k), rest => y => emit(k, rest, y <> acc))

def channels(layout: Layout) -> Nat:
  match layout:
    case Layout{_, _, _, _, _, _, _, _, n, _, _, _, _}:
      n

def leaf(n: Nat, +i: U32, +layout: Layout, mem: Array<U32>,
         acc: List<&2, U32>) -> Array<U32> & List<&2, U32>:
  match n:
    case 0n:
      (mem, acc)
    case 1n++k:
      with2(Array<U32>, Array<U32>, Array<U32> & List<&2, U32>,
        row(layout, (i + U32.from_nat(k) : U32), mem), m => ys =>
          leaf(k, i, layout, m, emit(channels(layout), ys, acc)))

def join(left: Array<U32> & List<&2, U32>, right: Array<U32> & List<&2, U32>) -> Array<U32> & List<&2, U32>:
  (ma, a) = left
  (_, b) = right
  (ma, List.append(&2, U32, a, b))

def tree(d: Nat, +i: U32, +n: U32, +layout: Layout, mem: Array<U32>) -> Array<U32> & List<&2, U32>:
  match d:
    case 0n:
      leaf(U32.to_nat(n), i, layout, mem, Nil{})
    case 1n++p:
      +half = (n >> 1n : U32)
      with2(Array<U32>, Array<U32>, Array<U32> & List<&2, U32>, Array.clone(U32, mem), a => b =>
        (l r = tree(p, i, half, layout, a) tree(p, (i + half : U32), (n - half : U32), layout, b);
         join(l, r)))
