# Non-normative kernel laws. No claim about backend equivalence or internal widths.
import Base
import ./Kernel.bend as K
import ./Q30.bend as Q

def right_first(+d: Nat, +i: U32, +n: U32, +layout: K.Layout, mem: Array<U32>) ->
    Array<U32> & List<&2, U32>:
  +half = (n >> 1n : U32)
  K.with2(Array<U32>, Array<U32>, Array<U32> & List<&2, U32>, Array.clone(U32, mem), a => b =>
    (r = K.tree(d, (i + half : U32), (n - half : U32), layout, b);
     l = K.tree(d, i, half, layout, a);
     K.join(l, r)))

law fork_is_ordered:
  for +d: Nat
  for +i: U32
  for +n: U32
  for +layout: K.Layout
  for mem: Array<U32>
  {K.tree(1n+d, i, n, layout, mem) == right_first(d, i, n, layout, mem) : Array<U32> & List<&2, U32>}

law level_fits_byte:
  for z: Q.Wide
  {True{} == (Q.level(z) < 256 : U32) : Bool}
