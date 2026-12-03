"""
Demo 5 - Scaling: reads, latency and throughput from 160 weights to 1B.

The real bottleneck of NAND-as-a-multiplier is NOT the cell physics: it is
(1) one 1-bit result per bitline per read, and (2) moving those bits out
over an 8-bit bus. In-array summation helps only by putting several inputs
into ONE output bit (sign-only neurons, or coarse levels).

Assumptions (edit them): tR = 25 us (SLC), 5 us command overhead, bus
10 MB/s (Pico GPIO bit-bang) or 40 MB/s (PIO / FPGA, ONFI async mode 4-5),
only the needed columns are transferred (random data output 05h/E0h).
Baselines (binary XNOR-popcount MAC/s, rough): pendrive 8051 controller
~2e7, RP2040 ~2e8, laptop CPU (AVX2) ~1e11.
"""
from nand_physics import NandParams
from nand_mvm import plan_layer

SLC = NandParams()                                     # 2 KB page, 1 Gbit
MLC_AS_SLC = NandParams(page_bytes=18048, pages_per_block=256, n_blocks=4096,
                        t_read_us=60.0)               # SLC-mode read on MLC die

layers = [
    ("milestone (16x8 + 8x4)", [(16, 8), (8, 4)]),
    ("1M  (1024x1024)", [(1024, 1024)]),
    ("10M (2048x4883)", [(2048, 4883)]),
    ("10M wide (640x16384)", [(640, 16384)]),
    ("1B  (32768x32768)", [(32768, 32768)]),
]
BASE = {"8051": 2e7, "RP2040": 2e8, "laptop": 1e11}

for chip_name, chip in (("SLC 1Gb, 2KB page", SLC), ("MLC-as-SLC, 16KB page", MLC_AS_SLC)):
    for bus in (10.0, 40.0):
        print(f"\n=== {chip_name}, bus {bus:.0f} MB/s, M=8 slots ===")
        print(f"{'workload':26s} {'weights':>11s} {'exact ms':>10s} {'sign ms':>9s}"
              f" {'MAC/s exact':>12s} {'MAC/s sign':>11s} {'BL use':>7s}")
        for name, ls in layers:
            w = sum(a * b for a, b in ls)
            te = ts = 0.0
            use = []
            for n_in, n_out in ls:
                pl = plan_layer(n_in, n_out, chip, slots=8, bus_mbyte_s=bus)
                te += pl.t_exact_ms
                ts += pl.t_sign_ms
                use.append(pl.bitline_utilisation)
            print(f"{name:26s} {w:11,d} {te:10.2f} {ts:9.2f} {w/te*1e3:12.2e}"
                  f" {w/ts*1e3:11.2e} {min(use)*100:6.1f}%")
print("\nbaselines (binary MAC/s):", ", ".join(f"{k} {v:.0e}" for k, v in BASE.items()))
print("Capacity: complement storage needs 2 cells/weight -> 1B weights = 2 Gbit"
      "\n(more than a 1 Gbit SLC chip; fine for a 64-128 Gbit MLC used as SLC).")
