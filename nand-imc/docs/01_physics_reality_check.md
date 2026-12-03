# 01 · Physics reality check

This page checks each assumption in the brief against how NAND actually
works and against the simulator in `sim/`. Where the brief needs
correcting, the correction changes what to build first.

## Summary

| Brief assumption | Verdict | Consequence |
|---|---|---|
| Inputs are voltages V on word lines, I = G·V | **No.** Word-line voltages come from on-chip charge pumps and can't be driven from outside. | Inputs are **binary**: a block/word line is either selected or not. You only get I = G_on·x with x ∈ {0,1}. |
| Many cells on one bitline add currents (Kirchhoff) | **Only with multi-block sensing**, which needs a vendor **test mode**. | Not reachable with public commands on any chip you can buy. |
| Read-retry sweep digitises the summed bitline current | **No.** Read-retry shifts the *gate* voltage of the selected word line, not the sense amp's current threshold. | Fine for per-cell Vth maps, useless for counting (`demo_03` C). Counting needs a sense-time or precharge trim, which is also a test mode. |
| SLC chip + read-retry | **Conflict.** Old SLC parts (K9F1G08, W29N01, …) have **no** read-level control. | Use SLC for bring-up and public-command physics. Read-level work needs a salvaged MLC (SK hynix 1x-nm, documented in Linux). |
| A ~16-level read sweep gives ~4-bit outputs and multiplies operations | True, and the cost is larger than it looks. | A full thermometer over M summed inputs costs **M reads, the same as reading each input separately**. Analog summation only saves reads for sign-only neurons or coarse levels (≤ M×). |
| Route A (Phison custom firmware) | **No physics gain.** The controller reaches the NAND through the same command set a Pico uses. | Drop it. Months of reverse engineering buy nothing over Routes B/C. |
| At 10M weights: 10-100× slower than a laptop | **Optimistic.** The model gives ~500-2000× slower (`demo_05`). | The bottleneck is 1 bit per bitline per read leaving over an 8-bit bus, not the physics. |
| Precision 4-8 bits, use 1-bit/ternary weights | Agree. | Kept: binary weights, XNOR complement layout, noise-aware training. |

## What NAND really computes

A NAND string is **64 cells in series** between a bitline and the source line.
A read applies V_read (≈0 V on SLC) to the selected word line and V_pass
(≈5 V) to the other 63. The sense amp asks one question: does this string
pull more than I_trip (~0.2 µA) within the sense time?

* **Multi-word-line in one block** (several cells of one string selected):
  current flows only if *all* of them conduct, so you get **AND**.
* **Multi-block** (one string from each of several blocks on the same
  bitline): the currents add. At the normal I_trip one conducting string is
  enough, so you get **wired-OR** (`demo_03` A). This is what Flash-Cosmos
  (MICRO 2022) uses for bulk bitwise AND/OR.
* **A count / dot product** needs the sense amp to compare the *sum* against
  several thresholds. Only trims inside the sensing circuit can do that, and
  they are only exposed in test modes.

So in-NAND multiply-accumulate is real physics, but the knob that turns it
into an ADC is not on the public interface. Vendor test-mode entry sequences
are confidential and chip-specific. **Don't fuzz opcodes.** Unknown commands
can enter modes that rewrite trim/OTP data and permanently or *silently*
change the die. The realistic routes to test modes are:

1. A research collaboration with a group that already has vendor access
   (e.g. the ETH Zürich SAFARI group behind Flash-Cosmos, or Indian
   institutes with memory-industry ties).
2. A vendor NDA, which is plausible once you have published Level-0/1 results.

## What you *can* prove with public commands (any SLC chip)

The simulator says these are measurable, and the experiments implement them:

1. **Analog storage.** Aborting a program with RESET (0xFF) leaves cells
   anywhere between erased and programmed (`demo_01`, `exp02`). This is the
   "partial programming" technique from the flash-fingerprinting
   literature.
2. **Per-cell analog program-and-verify done by the host.** Repeated aborted
   programs with inhibit masks park every cell within ~20 mV of the read
   edge (`demo_01` b), using one erase cycle.
3. **Physical summation along the string.** An edge cell's read probability
   depends on the **sum** of the series resistances of the other cells,
   mainly those on the *source* side (source degeneration). The simulator
   predicts ~0.8 mV apparent Vth shift per programmed source-side
   neighbour, ~0 for drain-side ones. A differential design (bitline halves
   A/B in the same read) measures this with a 95% CI far from zero
   (`demo_02`, `exp03`).
   **Honest framing:** this proves the chip's physics adds things up (KVL in
   the string), but the summands are *stored states*, not runtime inputs. It
   is a physics proof, not a usable multiplier.
4. **Bit-exact binary MVM with in-NAND products.** Weights live in cells,
   every page read computes XNOR(x_i, W_i,:) across all bitlines at once,
   and the controller adds the bits (`exp06`). This hits milestone 1
   ("results match a normal computer") with the sum done digitally.

## Levels of ambition

| Level | Needs | Proves |
|---|---|---|
| 0 | any 3.3 V SLC TSOP48 + Pico | analog storage, string summation physics, exact binary MVM |
| 1 | salvaged SK hynix 1x-nm MLC (read-level registers) | mV-resolution Vth maps, verified analog weights, drift/disturb data |
| 2 | vendor test mode (collaboration/NDA) | runtime-input analog dot products on bitlines (`demo_03` B, `demo_04`) |
| 2′ | your own crossbar (PCB, then FPGA + analog front-end, then shuttle) | runtime-input MVM with a real per-column ADC |

Levels 0 and 1 cost under ₹3,000. Level 2 is gated by access, not money,
so plan to reach Level 2′ in parallel.

## Simulator numbers you will refer back to

The simulator models a 50-90 nm planar SLC part with order-of-magnitude
parameters, not calibrated to any specific chip.

* Erased string current ≈ 2.4 µA, mostly set by the 63 pass cells' series
  resistance. tPROG ≈ 350 µs.
* Count readout with a sense-trip sweep (test mode, `demo_03` B): exact
  count 100% at M=4, 95% at M=8, 72% at M=16, 35% at M=32. The limits are
  string-to-string spread (~10%), sense-amp offset (~5%) and the shared
  bitline resistance compressing large sums.
* Read-voltage sweep for counting (`demo_03` C): the trip point moves
  ~0.1-0.2 V per doubling of k, against a 0.4-0.9 V cell-to-cell spread. It
  doesn't work.
* End-to-end 160-weight network (`demo_04`): exact mode agrees with the CPU
  100%. Analog M=8 agrees 92% (96% with noise-aware training). M=16 agrees
  68-78%.
