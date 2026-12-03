# Non-normative benchmark harness; IO is outside the proof surface.
import Base
import ./Kernel.bend as K

def decode(bytes: List<&2, U32>, +i: U32, mem: Array<U32>) -> Array<U32>:
  match bytes:
    case a <> b <> c <> d <> rest:
      v = (a .|. (b << 8n) .|. (c << 16n) .|. (d << 24n) : U32)
      decode(rest, (i + 1 : U32), mem[i] <- v)
    case _:
      mem

def write_block(out: File, pairs: Array<U32> & List<&2, U32>, before: Nat) ->
    IO(File & Array<U32> & Nat):
  (mem, levels) = pairs
  do IO<File & Array<U32> & Nat>:
    after : Nat <- IO.now()
    ret : File & Result<&1, &1, U32 & String, Unit> <- File.write_bytes(out, levels)
    K.with2(File, Result<&1, &1, U32 & String, Unit>, IO(File & Array<U32> & Nat), ret,
      next => status => do IO<File & Array<U32> & Nat>:
        IO.pass(Unit, status)
        return (next, mem, Nat.sub(after, before)))

def blocks(n: Nat, +layout: K.Layout, +start: U32, +size: U32, +fork: Nat,
           out: File, mem: Array<U32>, elapsed: Nat) -> IO(Unit):
  match n:
    case 0n:
      do IO<Unit>:
        File.close(out)
        IO.print("kernel_ms=" ++ Nat.show(elapsed))
    case 1n+k:
      do IO<Unit>:
        before : Nat <- IO.now()
        block : Array<U32> & List<&2, U32> = K.tree!(fork, start, size, layout, mem)
        next : File & Array<U32> & Nat <- write_block(out, block, before)
        K.with3(File, Array<U32>, Nat, IO(Unit), next, dest => shared => ms =>
          blocks(k, layout, (start + size : U32), size, fork, dest, shared, Nat.add(elapsed, ms)))

def run_config(out: File, mem: Array<U32>, header: List<&2, U32>) -> IO(Unit):
  match header:
    case a <> b <> c <> nb <> nc <> rank <> width <> depth <> channels <> omega <> w1 <> w2 <> w3 <>
         start <> size <> count <> fork <> Nil{}:
      layout = {K.Layout{a, b, c, nb, nc, U32.to_nat(rank), U32.to_nat(width),
        U32.to_nat(depth), U32.to_nat(channels), omega, w1, w2, w3} : K.Layout}
      blocks(U32.to_nat(count), layout, start, size, U32.to_nat(fork), out, mem, 0n)
    case _:
      do IO<Unit>:
        File.close(out)
        IO.die(Unit, 1, "expected 17 config arguments")

def parse_word(result: Maybe<&2, U32>) -> U32:
  match result:
    case Some{word}:
      word
    case None{}:
      0

def parse(args: List<String>) -> List<&2, U32>:
  match args:
    case Nil{}:
      Nil{}
    case h <> t:
      parse_word(U32.read(h)) <> parse(t)

def run(args: List<String>) -> IO(Unit):
  match args:
    case _ <> path <> dest <> config:
      do IO<Unit>:
        src : File <- IO.try(File, File.open(path, "r"))
        bytes : File & Result<&1, &1, U32 & String, List<&2, U32>> <- File.read_bytes(src, 524288)
        K.with2(File, Result<&1, &1, U32 & String, List<&2, U32>>, IO(Unit), bytes,
          file => data => do IO<Unit>:
            File.close(file)
            values : List<&2, U32> <- IO.pass(List<&2, U32>, data)
            out : File <- IO.try(File, File.open(dest, "w"))
            run_config(out, decode(values, 0, [0 : U32*131072n]), parse(config)))
    case _:
      IO.die(Unit, 1, "expected input, output and layout arguments")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    run(args)
