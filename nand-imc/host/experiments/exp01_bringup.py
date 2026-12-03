"""
Experiment 1 - Bring-up: is the chip alive, wired right, and digitally sane?

  1. RESET, READ ID (decode maker), ONFI signature + parameter page.
  2. Check factory bad-block marker of the chosen block (BEFORE erasing).
  3. Erase -> verify all 0xFF.  Program random data -> read back -> count
     bit errors.  Record tBERS and tPROG (the busy times are themselves
     useful later: tPROG grows when cells are slow to program).

Run:  python exp01_bringup.py --sim
      python exp01_bringup.py --port /dev/ttyACM0 --chip w29n01hv --block 100
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nandio import MAKERS, add_backend_args, open_backend  # noqa: E402


def onfi_summary(pp: bytes):
    u32 = lambda o: int.from_bytes(pp[o:o + 4], "little")
    u16 = lambda o: int.from_bytes(pp[o:o + 2], "little")
    return {
        "manufacturer": pp[32:44].decode(errors="replace").strip(),
        "model": pp[44:64].decode(errors="replace").strip(),
        "data_bytes_per_page": u32(80),
        "spare_bytes_per_page": u16(84),
        "pages_per_block": u32(92),
        "blocks_per_lun": u32(96),
        "luns": pp[100],
        "addr_cycles(row|col<<4)": hex(pp[101]),
        "bits_per_cell": pp[102],
        "max_erase_cycles(mantissa,exp)": (u16(105), pp[107]),
        "nop_partial_programs": pp[110],
    }


def main():
    ap = argparse.ArgumentParser()
    add_backend_args(ap)
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--force", action="store_true", help="use block even if marked bad")
    a = ap.parse_args()
    nand = open_backend(a)
    log = {}

    nand.reset()
    ident = nand.read_id(0x00, 8)
    log["id"] = ident.hex()
    print(f"READ ID: {ident.hex(' ')}   maker: {MAKERS.get(ident[0], 'unknown')}")
    if ident[:2] in (b"\xff\xff", b"\x00\x00"):
        print("!! ID is all 1s/0s: check power, CE#, WE#/RE# wiring, and the 10k pull-up on R/B#")
        return
    pp = nand.onfi_param_page()
    if pp:
        s = onfi_summary(pp)
        log["onfi"] = s
        print("ONFI parameter page:")
        for k, v in s.items():
            print(f"   {k:34s} {v}")
        g = nand.geo
        if s["data_bytes_per_page"] + s["spare_bytes_per_page"] != g.page_bytes or \
                s["pages_per_block"] != g.pages_per_block:
            print(f"!! geometry preset '{g.name}' does not match the chip - pick another --chip")
            return
    else:
        print("no ONFI signature (normal for older Samsung/Hynix parts); trusting --chip preset")

    b = a.block
    bad = nand.is_factory_bad(b)
    print(f"block {b}: factory bad-block marker {'PRESENT' if bad else 'clean'}")
    if bad and not a.force:
        print("pick another --block (never erase factory-bad blocks: the marker is lost)")
        return

    t_ers, ok = nand.erase(b)
    page0 = nand.read(nand.row(b, 0))
    n_not_ff = sum(x != 0xFF for x in page0)
    print(f"erase: tBERS={t_ers:.0f} us status={'pass' if ok else 'FAIL'}; bytes != FF after erase: {n_not_ff}")

    rng = np.random.default_rng(1)
    errs, tprog = [], []
    for pg in range(4):
        data = rng.integers(0, 256, nand.geo.page_bytes, dtype=np.uint8).tobytes()
        t, ok = nand.program(nand.row(b, pg), data)
        back = nand.read(nand.row(b, pg))
        e = int(np.unpackbits(np.frombuffer(data, np.uint8) ^ np.frombuffer(back, np.uint8)).sum())
        errs.append(e)
        tprog.append(t)
        print(f"page {pg}: tPROG={t:.0f} us status={'pass' if ok else 'FAIL'} bit errors={e}")
    log.update(block=b, tBERS_us=t_ers, tPROG_us=tprog, bit_errors=errs)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "exp01.json"), "w") as f:
        json.dump(log, f, indent=2, default=str)
    print("PASS: digital bring-up OK" if max(errs) <= 2 else "check wiring/timing: too many bit errors")


if __name__ == "__main__":
    main()
