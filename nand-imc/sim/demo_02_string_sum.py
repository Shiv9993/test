"""
Demo 2 - Physical SUMMATION along a NAND string, with public commands only.

A NAND string is a series circuit: every unselected cell adds a resistance
that depends on its stored charge (Kirchhoff's voltage law sums them). A
cell parked exactly at the read edge (demo 1b) is a sensitive detector of
that sum: the more programmed cells below it, the higher its source
voltage, the less current it passes, the more often it reads as 0.

This demo predicts how big the effect is, and the experimental design that
separates it from the two known confounders:
  * WL-to-WL capacitive coupling   -> never program WL s-1 or s+1
  * temperature / drift / read noise -> differential: half the bitlines
    (set A) get the programmed neighbours, the other half (set B) do not,
    and both halves are read in the SAME page read.
Prediction: source-side neighbours matter much more than drain-side ones.
"""
import numpy as np
from nand_physics import NandArray, NandParams

p = NandParams(page_bytes=256)
N_READS = 64
S = 32                                     # edge word line


def make_edge_cells(a, block):
    a.erase(block)
    row = block * p.pages_per_block + S
    done = np.zeros(p.cells_per_page, bool)
    t = 60.0
    while not done.all():
        a.program(row, done.astype(np.uint8), abort_us=t)
        done |= a.read(row) == 0
        t += 1.0
    return row


def p_one(a, row, mask):
    acc = np.zeros(p.cells_per_page)
    for _ in range(N_READS):
        acc += a.read(row)
    return (acc / N_READS)[mask].mean()


def apparent_shift_mv(a, row, mask_a, mask_b):
    """Sim-only ground truth: Vref at which the median cell trips."""
    lo = np.full(p.cells_per_page, -0.5)
    hi = np.full(p.cells_per_page, 0.5)
    for _ in range(30):                    # per-cell bisection on Vref
        mid = 0.5 * (lo + hi)
        on = a.string_currents(row, mid, noise=False) > p.i_trip
        hi = np.where(on, mid, hi)
        lo = np.where(on, lo, mid)
    trip = 0.5 * (lo + hi)
    return (np.median(trip[mask_a]) - np.median(trip[mask_b])) * 1e3


def run(side):
    a = NandArray(p, seed=7)
    blk = 3
    row = make_edge_cells(a, blk)
    cols = np.arange(p.cells_per_page)
    mask_a = (cols // 8) % 2 == 0          # alternate bytes: A / B
    mask_b = ~mask_a
    pattern = (~mask_a).astype(np.uint8)   # 0 (program) on A columns only
    if side == "source":
        wls = [w for w in range(0, S - 1)]               # WL0..WL30 (skip S-1)
    else:
        wls = [w for w in range(p.pages_per_block - 1, S + 1, -1)]  # 63..34
    print(f"\n-- neighbours on the {side.upper()} side of WL{S} --")
    print("  k  P1(A)   P1(B)   P1(A)-P1(B)  true dVth_apparent(mV)")
    base = None
    for k in range(0, len(wls) + 1):
        if k > 0:
            a.program(blk * p.pages_per_block + wls[k - 1], pattern)
        if k % 5 == 0 or k == len(wls):
            pa, pb = p_one(a, row, mask_a), p_one(a, row, mask_b)
            sh = apparent_shift_mv(a, row, mask_a, mask_b)
            print(f" {k:2d}  {pa:.3f}  {pb:.3f}   {pa - pb:+.3f}       {sh:+6.1f}")


if __name__ == "__main__":
    run("source")
    run("drain")
    print("\nReading the result: a monotonic, roughly linear drop of P1(A)-P1(B)"
          "\nwith k on the source side is the string physically summing the"
          "\nresistances of k cells. The B half is the in-read control.")
