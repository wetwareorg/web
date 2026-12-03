# Non-normative. These proofs are independent of the benchmark harness.
import Base
import ./LAWS.bend as Laws
import ./Q30.bend as Q

def clip_fits(fits: Bool, +x: U32, eq: {fits == (x < 256 : U32) : Bool}) ->
    {True{} == (Q.clip_branch(x, fits) < 256 : U32) : Bool}:
  match fits:
    case True{}:
      eq
    case False{}:
      {==}

def Laws.level_fits_byte(z):
  +x = Q.unclamped_level(z)
  clip_fits((x < 256 : U32), x, {==})

def Laws.fork_is_ordered(d, i, n, layout, mem):
  {==}
