"""
Experiment 5 - READ-ONLY identification probe.

Collects everything a chip will tell you without writing anything:
  READ ID at 0x00 (maker/device), 0x20 (ONFI), 0x40 (JEDEC); ONFI parameter
  page; GET FEATURES at the documented ONFI feature addresses plus the
  vendor range. Output goes to results/exp05_probe.txt; keep it with the
  chip - you need it to look up datasheets, Linux driver support and
  read-retry capability.

What this script deliberately does NOT do: send undocumented commands or
SET FEATURES writes. Unknown opcodes on NAND can enter factory test modes
that rewrite trim/OTP data and permanently brick the die or (worse) change
it silently. Vendor test-mode entry sequences are confidential; the
realistic path to multi-word-line sensing is a research collaboration or a
vendor NDA, not opcode fuzzing (see docs/01_physics_reality_check.md).

Run:  python exp05_probe.py --port /dev/ttyACM0
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nandio import MAKERS, add_backend_args, open_backend  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ONFI_FEATURES = {0x01: "timing mode", 0x02: "NV-DDR2 config", 0x10: "I/O drive strength",
                 0x80: "vendor: output drive", 0x81: "vendor: R/B# pull-down",
                 0x89: "vendor: read retry (Micron)", 0x90: "vendor: array op mode (Micron)",
                 0x91: "vendor"}


def main():
    ap = argparse.ArgumentParser()
    add_backend_args(ap)
    ap.add_argument("--all-features", action="store_true",
                    help="GET FEATURES on every address 0x00-0xFF (read-only)")
    ap.add_argument("--backup-otp", action="store_true",
                    help="SK hynix 1x-nm only: save the factory read-retry OTP table")
    a = ap.parse_args()
    nand = open_backend(a)
    lines = []
    say = lambda s: (print(s), lines.append(s))
    nand.reset()
    for addr, what in ((0x00, "ID"), (0x20, "ONFI sig"), (0x40, "JEDEC sig")):
        d = nand.read_id(addr, 8)
        say(f"READ ID 0x{addr:02X} ({what}): {d.hex(' ')}  {d!r}")
    say(f"maker: {MAKERS.get(nand.read_id(0, 1)[0], 'unknown')}")
    pp = nand.onfi_param_page()
    if pp:
        say("ONFI parameter page (256 B):")
        for i in range(0, 256, 32):
            say("   " + pp[i:i + 32].hex(" "))
        feats = range(256) if a.all_features else ONFI_FEATURES
        for f in feats:
            say(f"GET FEATURES 0x{f:02X} {ONFI_FEATURES.get(f, ''):30s}: {nand.get_features(f).hex(' ')}")
    else:
        say("no ONFI page: GET FEATURES skipped (pre-ONFI parts may not implement it)")

    jp = nand.jedec_param_page() if hasattr(nand, "jedec_param_page") else None
    if jp:
        say("JEDEC parameter page (512 B; geometry at bytes 80-99, same layout as ONFI):")
        for i in range(0, 512, 32):
            say("   " + jp[i:i + 32].hex(" "))

    # Read-level (read-retry) capability verdict, per the Linux MTD drivers
    ident = nand.read_id(0x00, 8)
    jedec = nand.read_id(0x40, 5) == b"JEDEC"
    if ident[0] == 0xAD and jedec and (ident[5] >> 4) == 4:
        say("VERDICT: SK hynix 1x-nm MLC with JEDEC ID -> register read-retry "
            "(0x36/0x16, regs CC BF AA AB CD AD AE AF) as in Linux nand_hynix.c")
        if a.backup_otp and hasattr(nand, "hynix_read_retry_otp"):
            otp = nand.hynix_read_retry_otp()
            path = os.path.join(OUT, "hynix_rr_otp.bin")
            os.makedirs(OUT, exist_ok=True)
            with open(path, "wb") as fh:
                fh.write(otp)
            say(f"read-retry OTP backed up to {path} ({len(otp)} bytes)")
    elif ident[0] == 0x2C and pp:
        say("VERDICT: Micron ONFI part -> check GET FEATURES 0x89 / ONFI vendor block "
            "for read-retry modes (Linux nand_micron.c); SLC parts usually have none")
    else:
        say("VERDICT: no publicly documented read-level control known for this part. "
            "Fine for exp01-03 (public commands only).")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "exp05_probe.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
