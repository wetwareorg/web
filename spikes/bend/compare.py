"""Non-normative, byte-for-byte Q30 comparison and throughput benchmark."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

SPIKE = Path(__file__).resolve().parent
ROOT = SPIKE.parents[1]
sys.path.insert(0, str(ROOT))
from ref import web


def input_words(network, axes):
    grid = network["grid"]
    width = network["hidden"]
    words = web.sine_table()[:-1].tolist()
    offsets = []
    for axis in [*axes, *([np.zeros(1, np.int64)] * (3 - len(grid)))]:
        offsets.append(len(words))
        words.extend(axis.tolist())
    layers = []
    matrices, biases = network["params"][::2], network["params"][1::2]
    for w, b in zip(matrices, biases):
        layers.append(len(words))
        q24 = (np.column_stack((w.T, b)) * (1 << web.WEIGHT_Q)).astype(np.int64)
        for value in q24.flat:
            hi, lo = divmod(int(value), 1 << web.WEIGHT_Q)
            words.extend((hi, lo))
    if len(words) > 131072:
        raise ValueError("input exceeds the Bend runner's array capacity")
    padded_grid = (*grid, *([1] * (3 - len(grid))))
    layout = [*offsets, *padded_grid[1:], len(grid), width,
              (width - 1).bit_length(), network["d_out"], network["omega0"], *layers]
    return np.asarray(words, dtype=np.int64).astype("<u4").tobytes(), layout


def reference_compare(network, axes, path, start, count):
    digest = hashlib.sha256()
    seconds = 0.0
    with path.open("rb") as output:
        for i in range(start, start + count, web.DECODE_ROWS):
            rows = np.arange(i, min(i + web.DECODE_ROWS, start + count))
            indices = np.unravel_index(rows, network["grid"])
            x = np.stack([axis[index] for axis, index in zip(axes, indices)], axis=1)
            before = perf_counter()
            expected = web.exact_forward(x, network["params"], network["omega0"]).tobytes()
            seconds += perf_counter() - before
            actual = output.read(len(expected))
            if actual != expected:
                bad = next((j for j, (a, b) in enumerate(zip(actual, expected)) if a != b), len(actual))
                row, channel = divmod(bad, network["d_out"])
                found = actual[bad] if bad < len(actual) else "EOF"
                raise SystemExit(f"mismatch at row {i + row}, channel {channel}: "
                                 f"Bend {found}, Python {expected[bad]}")
            digest.update(actual)
        if output.read(1):
            raise SystemExit("Bend emitted trailing bytes")
    return digest.hexdigest(), seconds


def compare(binary, work, name, args):
    network = web.unpack((ROOT / "samples" / name).read_bytes())
    axes = [web.exact_axis(length) for length in network["grid"]]
    total = math.prod(network["grid"])
    start = args.start
    count = total - start if args.rows is None else args.rows
    if not 0 <= start < total or not 0 < count <= total - start:
        raise SystemExit(f"{name}: row range is outside [0, {total})")
    block = math.gcd(count, args.block)
    layout_data, layout = input_words(network, axes)
    src, dst = work / "input.bin", work / "levels.bin"
    src.write_bytes(layout_data)
    bend_times, python_times = [], []
    for _ in range(args.repeat):
        if dst.exists():
            dst.unlink()
        command = [str(binary), str(src), str(dst),
                   *map(str, [*layout, start, block, count // block, args.fork_depth]),
                   "+RTS", "--threads", str(args.threads), "--gpu", "on" if args.gpu else "off"]
        before = perf_counter()
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE, check=True)
        wall = perf_counter() - before
        timing = re.fullmatch(r"kernel_ms=(\d+)\n", result.stdout)
        if timing is None:
            raise SystemExit(f"unexpected Bend runner output: {result.stdout!r}")
        kernel = int(timing[1]) / 1000
        digest, python_time = reference_compare(network, axes, dst, start, count)
        bend_times.append(kernel)
        python_times.append(python_time)
        rate = f"{count / kernel:,.0f} rows/s" if kernel else "<1 ms resolution"
        print(f"{name}: PASS rows [{start}, {start + count}) / {total:,}, "
              f"{count * network['d_out']:,} exact bytes, sha256={digest}\n"
              f"  Bend {kernel:.3f}s kernel ({rate}), {wall:.3f}s process wall; "
              f"Python {python_time:.3f}s exact_forward ({count / python_time:,.0f} rows/s)",
              flush=True)
    if len(bend_times) > 1:
        bend_median, python_median = median(bend_times), median(python_times)
        bend_rate = f"{count / bend_median:,.0f} rows/s" if bend_median else "<1 ms resolution"
        print(f"  Median: Bend {bend_median:.3f}s ({bend_rate}); "
              f"Python {python_median:.3f}s ({count / python_median:,.0f} rows/s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bend", default=os.environ.get("BEND", "bend"))
    parser.add_argument("--sample", choices=("astronaut-64.web", "luma.web"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--rows", type=int, help="compare a contiguous slice, requiring --sample")
    parser.add_argument("--block", type=int, default=65536)
    parser.add_argument("--fork-depth", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--gpu", action="store_true", help="enable BendRT GPU dispatch; verify device availability separately")
    args = parser.parse_args()
    if min(args.block, args.threads, args.repeat) < 1 or not 0 <= args.fork_depth <= 8:
        parser.error("positive block size, thread count and repeats required; fork depth must be 0..8")
    if args.sample is None and (args.start or args.rows is not None):
        parser.error("--start and --rows require --sample")
    web.sine_table()
    with tempfile.TemporaryDirectory(prefix="web-bend-") as tmp:
        work = Path(tmp)
        binary = work / "exact_forward"
        subprocess.run([args.bend, str(SPIKE / "Run.bend"), "-o", str(binary)], check=True)
        for name in [args.sample] if args.sample else ["astronaut-64.web", "luma.web"]:
            compare(binary, work, name, args)


if __name__ == "__main__":
    main()
