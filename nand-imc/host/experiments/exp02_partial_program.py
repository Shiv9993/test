"""
Experiment 2 - Analog storage by aborted programming (public commands only).

(a) Abort sweep: for each abort time t: erase, program all-0 page, RESET at
    t us after confirm, read. Fraction of cells that read 0 vs t is the
    cumulative distribution of "time to cross the read level".
(b) Per-cell staircase (ONE erase): program the same page again and again
    with growing abort time; cells that already read 0 are inhibited
    (data bit 1). Records each cell's flip time = its analog programming
    speed. Leaves every cell parked just above the read level (needed for
    experiment 3).

Wear: (a) costs one erase per point; (b) costs ONE erase but programs the
page many times, far beyond the datasheet NOP limit (usually 1-4). That is
fine on a sacrificial block, but expect program-disturb on other pages.

Run:  python exp02_partial_program.py --sim
      python exp02_partial_program.py --port /dev/ttyACM0 --block 20
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nandio import add_backend_args, open_backend  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def staircase(nand, row, t0, dt, t_max, n_cells):
    """Host-side program-and-verify. Returns per-cell flip time (nan = never)."""
    flip_t = np.full(n_cells, np.nan)
    done = np.zeros(n_cells, bool)
    t = t0
    while t <= t_max and not done.all():
        nand.program_bits(row, done.astype(np.uint8), abort_us=t)
        now = nand.read_bits(row, n_cells) == 0
        new = now & ~done
        flip_t[new] = t
        done |= now
        t += dt
    return flip_t


def main():
    ap = argparse.ArgumentParser()
    add_backend_args(ap)
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--page", type=int, default=20)
    ap.add_argument("--tmax", type=float, default=400.0, help="us; ~1.5x typical tPROG")
    ap.add_argument("--dt", type=float, default=2.0, help="staircase step (us)")
    a = ap.parse_args()
    nand = open_backend(a)
    os.makedirs(OUT, exist_ok=True)
    n_cells = nand.geo.data_bytes * 8
    row = nand.row(a.block, a.page)

    print("(a) abort sweep")
    zeros = np.zeros(nand.geo.page_bytes * 8, np.uint8)
    rows = []
    for t in np.linspace(0, a.tmax, 21):
        nand.erase(a.block)
        nand.program_bits(row, zeros, abort_us=float(t))
        f0 = 1 - nand.read_bits(row, n_cells).mean()
        rows.append((t, f0))
        print(f"   abort {t:6.1f} us -> fraction programmed {f0:.4f}  " + "#" * int(40 * f0))
    with open(os.path.join(OUT, "exp02a_abort_sweep.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("abort_us", "frac_programmed"), *rows])

    print("\n(b) per-cell staircase (one erase)")
    nand.erase(a.block)
    # start just before the first cells move (from the sweep)
    t0 = next((t for t, f in rows if f > 0.001), a.tmax / 3) * 0.8
    flip = staircase(nand, row, t0, a.dt, a.tmax * 1.5, n_cells)
    ok = ~np.isnan(flip)
    print(f"   cells flipped: {ok.mean()*100:.1f}%   flip time: median {np.nanmedian(flip):.1f} us,"
          f" 5-95% {np.nanpercentile(flip, 5):.1f}-{np.nanpercentile(flip, 95):.1f} us")
    hist, edges = np.histogram(flip[ok], bins=15)
    for h, e in zip(hist, edges):
        print(f"   {e:7.1f} us | " + "#" * int(50 * h / max(hist.max(), 1)))
    np.save(os.path.join(OUT, "exp02b_flip_time.npy"), flip)
    print("\nThe spread of flip times is the cell-to-cell programming-speed"
          "\nvariation you must calibrate away when writing analog weights.")


if __name__ == "__main__":
    main()
