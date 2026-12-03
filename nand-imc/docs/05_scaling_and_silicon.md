# 05 · Scaling (100 → 1M → 10M → 1B) and the path to silicon

Numbers come from `sim/demo_05_scaling.py` (edit the assumptions there).
They are binary-weight layers on a 2 KB-page SLC, M = 8 inputs per read,
with only the needed columns transferred.

| workload | weights | exact mode, 10 MB/s bus | sign-only (test mode), 40 MB/s | binary MAC/s (exact → sign) |
|---|---|---|---|---|
| milestone 16×8 + 8×4 | 160 | 0.7 ms | 0.09 ms | 2e5 → 2e6 |
| 1024 × 1024 | 1M | 44 ms | 4 ms | 2.4e7 → 2.5e8 |
| 2048 × 4883 | 10M | 186 ms | 12 ms | 5e7 → 9e8 |
| 640 × 16384 (fills a page) | 10M | 150 ms | 6.5 ms | 7e7 → 1.6e9 |
| 32768 × 32768 | 1B | 16 s | 0.7 s | 7e7 → 1.6e9 |

Rough reference rates for binary XNOR-popcount: pendrive 8051 controller
~2e7 MAC/s, RP2040 ~2e8, a laptop CPU with AVX2 ~1e11.

How this compares with the brief's expectations:

* **100 params:** confirmed. Slower than any CPU (sub-ms against µs), and
  the value is the physics.
* **1M:** confirmed in exact mode (≈ the 8051 controller). Sign-only mode
  would match an RP2040.
* **10M:** beats the controller by 3-50×, but is **500-2,000× slower than a
  laptop**, not 10-100×.
* **1B:** fits in an MLC chip, but each inference takes about a second.

### Why it saturates

Every read produces **one bit per bitline**, and those bits must cross an
8-bit bus. At full-resolution analog readout you need M reads to recover a
count of M inputs, the same as reading the inputs one by one (doc 01). The
only levers are:

1. **Fewer output bits per MAC.** Use sign-only neurons, coarse levels, or
   a wider M. This is limited by the sum's noise (`demo_03`: M ≈ 8 is the
   sweet spot).
2. **Wider layers.** Use n_out ≈ page width. A 1024-wide layer uses only 6%
   of the bitlines.
3. **Parallel planes and chips.** Throughput scales linearly with bus
   count, and an FPGA can drive 4-8 chips at once.
4. **On-die accumulation.** A per-bitline counter plus popcount next to the
   page buffer removes the bus bottleneck. That is new silicon, and it is
   exactly what in-flash-compute papers propose to vendors.

So commodity NAND is a **proof-of-physics and capacity** platform, not a
speed platform. Speed needs a real crossbar with per-column ADCs, wired
layer to layer, as your brief already says.

## The 1B-parameter question: what real silicon would cost

These are order-of-magnitude figures. Verify current prices with the fab or
broker before planning around them.

| Approach | 1B weights needs | Feasible? | Rough cost |
|---|---|---|---|
| Commodity NAND + vendor-added on-die counters | 2 Gbit, i.e. a fraction of a die | yes, technically | needs a NAND vendor partner (not a shuttle) |
| Mask-ROM weights-in-silicon (digital, Taalas-style), ternary | ~1.6 Gbit of ROM | 130/180 nm: ~1,500-3,000 mm², **not one die**. 28 nm: ~150-250 mm² | 28 nm mask set ~$1-3M plus wafers |
| Analog SRAM/NOR/ReRAM crossbar tiles with column ADCs | 1B cells plus ADCs | research chips today hold millions to ~100M | multi-$M per tape-out at advanced nodes |
| **Your realistic first chip:** 130/180 nm crossbar test tile | 1k-64k weights, a few ADCs | yes | see the ladder below |

## The cheap ladder

1. **Simulation**, ₹0. This repo, then SPICE (ngspice) of a 4×4 crossbar
   cell, then IBM `aihwkit` for training against device noise.
2. **NAND Level 0/1**, under ₹3k. This repo's experiments; publishable
   measurements.
3. **PCB crossbar (Level 2′)**, ₹2-10k. 8×8 to 32×32 resistors or digital
   potentiometers, with op-amp transimpedance stages and a mux into the
   Pico ADC. Runtime-input I = G·V and Kirchhoff, measured.
4. **FPGA plus analog front-end**, ₹5-30k. Proves the full pipeline
   (DAC → array → ADC → digital nonlinearity → next layer) at speed.
5. **Shared shuttle.** Tiny Tapeout and open-PDK MPWs (SkyWater 130,
   GF180, IHP SG13G2), using OpenROAD/OpenLane, Magic, KLayout and ngspice.
   Efabless, which ran the earlier free Sky130 shuttles, closed in 2025.
   Check tinytapeout.com and IHP's open MPW schedule for what currently
   runs and what analog pins cost.
6. **Own die on a 130/180 nm MPW**, ~$7-20k for a few mm² through
   Europractice/MOSIS-type brokers. In India: SCL Mohali 180 nm via the
   **Chips to Startup (C2S)** programme, and the **DLI scheme** (MeitY) for
   startups.

Every one of those doors, plus incubators such as Silicon Catalyst and
university labs, asks for the same thing first: **a working small
prototype with measurements.** Steps 2-4 produce that for under ₹50k.

## Tricks that keep it cheap (all from your brief, endorsed)

Fixed-at-fabrication weights, ternary or binary weights, few shared ADCs
(sign-only hidden layers need **comparators**, not ADCs), noise-aware
training (shown in `demo_04`: +4% CPU agreement at M = 8), old nodes, MPW
shuttles, open PDKs and tools, and proving everything on FPGA before
tape-out.
