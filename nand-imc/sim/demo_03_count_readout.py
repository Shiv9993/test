"""
Demo 3 - Can a 1-bit sense amp read out an analog SUM of string currents?

This needs multi-block sensing (a vendor TEST MODE). The simulation answers
what you would get IF you had it, for the two possible "ADC" knobs:

  (A) nominal sensing                  -> wired-OR, not a count
  (B) sweep of the sense trip current  -> (sense-time / precharge trim)
  (C) sweep of the read voltage Vref   -> (read-retry style offset)

Each "1" string carries ~2.4 uA, set mostly by the series resistance of the
63 pass cells, not by the selected cell. That makes (B) a usable counter
for small M (limited by string-to-string spread, sense-amp offsets and the
shared bitline resistance that compresses large sums) and (C) a poor one:
the erased cells are so far on that shifting the gate voltage barely
changes their current until it reaches their (widely spread) Vth.
"""
import numpy as np
from nand_physics import NandArray, NandParams
from nand_mvm import NandBinaryLayer

p = NandParams(page_bytes=64)               # 512 bitlines -> fast
rng = np.random.default_rng(0)

print("== (A) nominal sensing of k conducting strings on one bitline ==")
a = NandArray(p, seed=1)
ones = np.ones(p.cells_per_page, np.uint8)
for b in range(4):
    a.erase(b)                              # erased = conducting everywhere
zero = np.zeros(p.cells_per_page, np.uint8)
for b in range(4):
    a.program(b * p.pages_per_block + 1, zero)   # WL1 programmed = blocking
for k in range(5):
    rows = [b * p.pages_per_block + (0 if b < k else 1) for b in range(4)]
    r = a.testmode_multi_block_read(rows).mean()
    print(f"  k={k} conducting of 4 -> fraction of bitlines reading 1: {r:.2f}")
print("  -> output is OR(k>0). A count needs a variable threshold.\n")

print("== (B) trip-current sweep: count accuracy vs slots sensed at once ==")
print("  M   exact-count%   RMSE(counts)   reads/group")
for M in (2, 4, 8, 16, 32):
    arr = NandArray(p, seed=2)
    n_out = p.cells_per_page
    W = rng.choice([-1, 1], (M, n_out))
    layer = NandBinaryLayer(arr, W, slots=M)
    trips = layer.calibrate_levels()
    errs = []
    for _ in range(4):
        x = rng.choice([-1, 1], M)
        ref = x @ W
        est, reads = layer.matvec_analog(x, trips)
        errs.append((est - ref) / 2)       # error in popcount units
    e = np.concatenate(errs)
    print(f" {M:3d}   {100*np.mean(e == 0):10.1f}   {np.sqrt(np.mean(e**2)):10.2f}   {reads:8d}")

print("\n== (C) read-voltage sweep: trip Vref vs number of conducting strings ==")
arr = NandArray(p, seed=3)
K = 16
for b in range(K):
    arr.erase(b)
cols = slice(0, p.cells_per_page)
print("  k   median trip Vref (V)   10-90% spread (V)")
for k in (1, 2, 4, 8, 16):
    rows = [b * p.pages_per_block for b in range(k)]
    lo = np.full(p.cells_per_page, -6.0)
    hi = np.full(p.cells_per_page, 1.0)
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        on = arr.testmode_multi_block_currents(rows, vref=mid) > p.i_trip
        hi = np.where(on, mid, hi)
        lo = np.where(on, lo, mid)
    t = 0.5 * (lo + hi)
    print(f" {k:3d}   {np.median(t):+8.3f}             {np.percentile(t, 90) - np.percentile(t, 10):.3f}")
print("  -> trip point moves by tens of mV per doubling of k, while the"
      "\n     cell-to-cell spread is ~0.4-0.9 V: counts overlap. Vref sweeps are"
      "\n     good for measuring single cells (Vth maps), not for counting.")
