"""
Experiment 4 - Threshold-voltage maps with a shifted read level.

Turns the 1-bit sense amp into a slow per-cell analog meter: read the same
page at many read-level settings; each cell's Vth is the setting where it
changes from 1 to 0. This is how you VERIFY analog weights (exp02) and
measure drift, disturb and temperature effects.

Read-level control is vendor specific and NOT on most SLC parts:
  --sim                      simulator, settings in mV
  --micron-rr N              Micron ONFI SET FEATURES 0x89, modes 0..N-1
                             (Linux nand_micron.c; few coarse steps)
  --hynix-reg R --values ... SK hynix 1x-nm MLC: write one read-level
                             register (Linux nand_hynix.c uses
                             CC BF AA AB CD AD AE AF) with each value.
                             Register meaning/units are undocumented:
                             sweep one register at a time, record raw values.
Settings are volatile; RESET / power cycle restores defaults (verify on
your part, and save the factory read-retry OTP first, see docs).

Run:  python exp04_vref_sweep.py --sim
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nandio import add_backend_args, open_backend  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    ap = argparse.ArgumentParser()
    add_backend_args(ap)
    ap.add_argument("--block", type=int, default=40)
    ap.add_argument("--page", type=int, default=10)
    ap.add_argument("--reads", type=int, default=4, help="reads per setting (majority)")
    ap.add_argument("--prepare", action="store_true", help="erase + program a pattern first")
    ap.add_argument("--micron-rr", type=int, default=0)
    ap.add_argument("--hynix-reg", type=lambda s: int(s, 16))
    ap.add_argument("--values", type=lambda s: int(s, 0), nargs="*")
    a = ap.parse_args()
    nand = open_backend(a)
    n = nand.geo.data_bytes * 8
    row = nand.row(a.block, a.page)

    if a.sim:
        settings = list(np.arange(-3500, 2001, 100))
        apply = nand.set_vref_mv
        label = "mV"
        a.prepare = True
    elif a.micron_rr:
        settings = list(range(a.micron_rr))
        apply = lambda m: nand.set_features(0x89, bytes([m, 0, 0, 0]))
        label = "micron-rr-mode"
    elif a.hynix_reg is not None and a.values:
        settings = a.values
        apply = lambda v: nand.hynix_set_regs([a.hynix_reg], [v])
        label = f"hynix-reg-{a.hynix_reg:02X}"
    else:
        raise SystemExit("this chip needs --micron-rr or --hynix-reg/--values (or use --sim)")

    if a.prepare:
        nand.erase(a.block)
        rng = np.random.default_rng(0)
        nand.program_bits(row, rng.integers(0, 2, nand.geo.page_bytes * 8))

    frac, trans = [], np.full(n, np.nan)
    prev = None
    for s in settings:
        apply(s)
        ones = sum(nand.read_bits(row, n) for _ in range(a.reads)) > a.reads / 2
        frac.append(ones.mean())
        if prev is not None:
            trans[(~prev) & ones & np.isnan(trans)] = s     # first setting where cell conducts
        prev = ones
        print(f"  {label} {s:>7}: fraction reading 1 = {ones.mean():.3f}  " + "#" * int(40 * ones.mean()))
    apply(0 if a.sim else settings[0])
    nand.reset()
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "exp04_vth_map.npz"), settings=settings, frac=frac, transition=trans)
    print("\nEach cell's transition setting approximates its Vth. Two humps = erased"
          "\nand programmed populations; their widths are your weight precision budget.")


if __name__ == "__main__":
    main()
