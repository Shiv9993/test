# 02 · Hardware: chip choice, wiring, power, parts list (India)

## Which chip

**Stage 1, bring-up and Level-0 physics (exp01, exp02, exp03, exp06).** Use a new
3.3 V, x8, 1 Gbit SLC in TSOP48. Buy 3-5, since they are sacrificial.

| Part | Notes |
|---|---|
| **Winbond W29N01HVSINA** (first choice) | In production, ONFI (exp01 checks geometry automatically), 2048+64 B page, 64 pages/block, 1024 blocks. HV = 3.3 V; avoid 1.8 V variants. |
| Micron MT29F1G08ABAEAWP | Same geometry, ONFI. |
| Samsung K9F1G08**U**0x | End of life, fine if you find it cheaply. **U** = 3.3 V; **R** = 1.8 V (don't use). Not ONFI, so check the datasheet geometry. |

**Stage 2, Level 1 (read-level control).** Salvage TSOP48 chips from old 8-32 GB
pendrives or cheap SSDs. You want an **SK hynix 1x-nm MLC**: maker byte
`0xAD`, `READ ID 0x40` returns `JEDEC`, and `(ID[5] >> 4) == 4`. That is
exactly the condition under which Linux `drivers/mtd/nand/raw/nand_hynix.c`
enables its register read-retry (`0x36` / reg-data pairs / `0x16`, regs
`CC BF AA AB CD AD AE AF`). `exp05_probe.py` prints this verdict and can
back up the factory read-retry OTP table. Do that first. Micron ONFI MLC
parts offer read-retry modes through SET FEATURES `0x89`, but only a few
coarse steps. Toshiba/Samsung MLC read-retry sequences are not in mainline
Linux, so skip them.

**Never use the pendrive's own controller (Route A).** It reaches the NAND
through the same commands, so it adds months and no physics.

## Controller

Use a Raspberry Pi Pico (RP2040) or Pico 2 (RP2350). Its 3.3 V GPIO matches
3.3 V NAND directly, so **no level shifters are needed**. The firmware
bit-bangs the ONFI asynchronous interface. Every NAND timing is a minimum,
so slow is always legal and only the abort delay needs µs precision. That
delay runs on the Pico. Move to an FPGA (e.g. Tang Nano 9K) only when bus
speed matters, which is after the physics is proven.

## Wiring (x8 TSOP48 ↔ Pico)

TSOP48 pin numbers below are the standard x8 SLC pinout (K9F1G08 /
W29N01 / MT29F1G08). **Check every one against your exact datasheet before
powering.** Some parts have extra VCCQ/VSSQ or DNU pins.

| Signal | TSOP48 pin | Pico GPIO | Pico physical pin |
|---|---|---|---|
| IO0 | 29 | GP0 | 1 |
| IO1 | 30 | GP1 | 2 |
| IO2 | 31 | GP2 | 4 |
| IO3 | 32 | GP3 | 5 |
| IO4 | 41 | GP4 | 6 |
| IO5 | 42 | GP5 | 7 |
| IO6 | 43 | GP6 | 9 |
| IO7 | 44 | GP7 | 10 |
| CLE | 16 | GP8 | 11 |
| ALE | 17 | GP9 | 12 |
| WE# | 18 | GP10 | 14 |
| RE# | 8 | GP11 | 15 |
| CE# | 9 | GP12 | 16 |
| WP# | 19 | GP13 | 17 |
| R/B# | 7 | GP14 | 19 |
| CE2# (dual-die parts only) | 10 (typ.) | GP15 | 20 |
| VCC | 12 **and** 37 | 3V3(OUT) | 36 |
| VSS | 13 **and** 36 | GND | 38 (and 3, 8, 13, 18) |

Passives:

* **R/B#**: 10 kΩ pull-up to 3.3 V. Required, because it is open-drain.
* **CE#**: 10 kΩ pull-up, so the chip stays deselected while the Pico boots.
* **WP#**: 10 kΩ pull-*down*. The chip stays write-protected unless the
  firmware drives it high, and the firmware boots with WP# low.
* **Decoupling**: 100 nF ceramic right at pin 12 and at pin 37, plus 10 µF
  near the chip.
* Optional 33-47 Ω series resistors on WE#/RE# if wires are long (ringing).
  Keep wires under 10 cm.

Power: the NAND draws ~10-30 mA active, which the Pico's 3V3(OUT) regulator
(~300 mA) handles easily. **No 5 V (VBUS/VSYS) may touch the chip.**

First power-up checklist:

1. With the chip **not** inserted, run `PINS`. You should see
   `pullup=FF pulldown=00`, meaning all eight data lines are free.
2. Insert the chip and run `PINS` again. The result should be the same
   (NAND outputs are high-Z while RE# is high), and `rb=1`.
3. Run `exp05_probe.py`, then `exp01_bringup.py`.

## Soldering a TSOP48

* Easiest: a **TSOP48 clamshell / ZIF socket adapter** (sold for EPROM
  programmers). You swap chips without soldering, which is ideal for
  sacrificial chips.
* Cheapest: a **TSOP48→DIP48 adapter PCB**. Tin the pads, add plenty of
  flux, drag-solder with a chisel tip, wick off bridges, and check every
  adjacent pair with a multimeter under a magnifier.
* Desoldering from a pendrive: hot air at ~330-360 °C, or low-melt alloy
  so the pads don't lift. Put Kapton tape on nearby parts.

## Parts list and approximate cost (India)

Prices are rough late-2026 ranges and not checked against live listings.
Compare Robu.in, element14 India, Mouser India (watch minimum-order and
shipping fees), LCSC (cheap chips, customs duty applies), and local markets
(Lamington Road, SP Road, Lajpat Rai).

| Item | Qty | ≈ ₹ |
|---|---|---|
| Raspberry Pi Pico (or Pico 2) | 1 | 350-650 |
| W29N01HVSINA (or MT29F1G08) | 3-5 | 150-350 each |
| TSOP48→DIP48 adapter **or** TSOP48 ZIF adapter | 3 / 1 | 100-250 each / 600-1,500 |
| Breadboard, jumpers, 10 kΩ, 100 nF, 10 µF | – | 250 |
| Flux, solder wick, fine tip | – | 300-600 |
| 8-ch 24 MHz logic analyser clone (strongly advised) | 1 | 500-900 |
| Old pendrives for MLC salvage | 3-5 | 0-100 each |
| Hot-air station (only for salvage) | 1 | 2,000-3,500 |

A minimal Level-0 setup costs about **₹1,500-2,500**. Add ~₹2,500 for
salvage.

## Lab hygiene that matters for analog work

* Temperature moves Vth. Log room temperature, avoid fans and sun, and let
  the chip settle for 10 minutes after power-up. The A/B differential
  design in exp03 cancels most of this drift.
* Keep a per-chip notebook: ID bytes, block numbers used, erase counts.
  SLC endurance is about 50k-100k cycles, and the 1-3k in the brief applies
  to TLC/QLC.
* Never erase factory-bad blocks. `is_factory_bad()` must run *before* the
  first erase.
