"""
Experiment 3 - THE FIRST PHYSICS EXPERIMENT: summation along a NAND string.

Claim under test: the read result of a cell depends on the SUM of the
series resistances of the other cells in its string (Kirchhoff's voltage
law, computed by the chip), not just on the cell itself.

Protocol (public commands only, one sacrificial block per side):
  1. Erase block. Park all cells of word line S just above the read level
     (staircase from exp02). These are the "edge" cells = sensitive detectors.
  2. Baseline: read WL S N times -> P1 per cell (fraction of reads = 1).
  3. Pattern: bitlines are split in two interleaved halves by byte:
       A = even bytes, B = odd bytes.
     Program neighbour word lines ONE AT A TIME with data 0 on A-columns and
     1 (inhibit) on B-columns. After each neighbour, re-read WL S N times.
     Skip S-1 and S+1 (capacitive WL-WL coupling would confound).
  4. Signal = P1(A) - P1(B) vs k (number of programmed neighbours).
     A and B come from the SAME page reads, so temperature / supply drift
     cancels. Run on the SOURCE side (WL < S) and, in a second block, the
     DRAIN side (WL > S).

What the physics predicts (sim/demo_02): a monotonic, nearly linear fall on
the source side (source degeneration of the edge cell), almost nothing on
the drain side. Seeing that asymmetry on real silicon is the evidence that
the chip is summing, and that the effect is not coupling or drift.
Extra controls worth doing: (i) swap A/B roles in a third block to cancel
any column bias; (ii) re-read the final state after 1 hour to rule out
charge loss.

Run:  python exp03_string_sum.py --sim
      python exp03_string_sum.py --port /dev/ttyACM0 --blocks 30 31
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nandio import add_backend_args, open_backend  # noqa: E402
from exp02_partial_program import staircase  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def p_one(nand, row, n_cells, n_reads):
    acc = np.zeros(n_cells)
    for _ in range(n_reads):
        acc += nand.read_bits(row, n_cells)
    return acc / n_reads


def run_side(nand, block, side, S, n_reads, t0, dt, tmax):
    ppb = nand.geo.pages_per_block
    n_cells = nand.geo.data_bytes * 8
    edge = nand.row(block, S)
    nand.erase(block)
    flip = staircase(nand, edge, t0, dt, tmax, n_cells)
    print(f"  edge cells parked: {np.mean(~np.isnan(flip))*100:.1f}% flipped")
    cols = np.arange(n_cells)
    A = (cols // 8) % 2 == 0
    B = ~A
    pattern = np.ones(nand.geo.page_bytes * 8, np.uint8)
    pattern[:n_cells][A] = 0
    wls = list(range(0, S - 1)) if side == "source" else list(range(ppb - 1, S + 1, -1))
    rows = []
    use = None
    per_cell = []                      # (k, P1 of used cells) for statistics
    for k in range(len(wls) + 1):
        if k:
            nand.program_bits(nand.row(block, wls[k - 1]), pattern)
        p1 = p_one(nand, edge, n_cells, n_reads)
        if use is None:     # cells genuinely at the edge carry the information
            use = (p1 > 0.02) & (p1 < 0.98)
        per_cell.append(p1)
        pa, pb = p1[A & use].mean(), p1[B & use].mean()
        rows.append((side, k, pa, pb, pa - pb))
        print(f"  {side:6s} k={k:2d}  P1(A)={pa:.3f}  P1(B)={pb:.3f}  diff={pa - pb:+.4f}")
    lo, hi = bootstrap_slope(np.array(per_cell), A & use, B & use)
    print(f"  {side}: 95% CI of slope (per programmed cell): [{lo:+.5f}, {hi:+.5f}]")
    return rows


def bootstrap_slope(P, mA, mB, n_boot=1000, seed=0):
    """Resample CELLS (the independent units) and refit slope of
    mean(P1_A) - mean(P1_B) versus k. P: (k, cells)."""
    rng = np.random.default_rng(seed)
    ia, ib = np.flatnonzero(mA), np.flatnonzero(mB)
    k = np.arange(P.shape[0])
    slopes = []
    for _ in range(n_boot):
        sa = rng.choice(ia, ia.size)
        sb = rng.choice(ib, ib.size)
        d = P[:, sa].mean(1) - P[:, sb].mean(1)
        slopes.append(np.polyfit(k, d, 1)[0])
    return np.percentile(slopes, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    add_backend_args(ap)
    ap.add_argument("--blocks", type=int, nargs=2, default=[30, 31], help="source-side, drain-side")
    ap.add_argument("--S", type=int, default=32, help="edge word line")
    ap.add_argument("--reads", type=int, default=32)
    ap.add_argument("--t0", type=float, default=60.0)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--tmax", type=float, default=600.0)
    a = ap.parse_args()
    nand = open_backend(a)
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for side, blk in zip(("source", "drain"), a.blocks):
        print(f"\n== {side} side, block {blk} ==")
        rows += run_side(nand, blk, side, a.S, a.reads, a.t0, a.dt, a.tmax)
    with open(os.path.join(OUT, "exp03_string_sum.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("side", "k", "P1_A", "P1_B", "diff"), *rows])
    src = [r[4] for r in rows if r[0] == "source"]
    drn = [r[4] for r in rows if r[0] == "drain"]
    slope = lambda d: np.polyfit(np.arange(len(d)), d, 1)[0]
    print(f"\nslope of diff vs k: source {slope(src):+.5f}/cell, drain {slope(drn):+.5f}/cell")
    print("PASS criterion: source CI entirely below 0 AND drain CI overlaps 0 (or is"
          "\nmuch smaller in magnitude). Repeat on >= 2 blocks and >= 2 chips.")


if __name__ == "__main__":
    main()
