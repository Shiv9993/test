# nand-imc: analog in-memory computing experiments on NAND flash

The goal: use a cheap NAND flash chip's own physics (charge-stored
conductances, series strings, bitline current summation, sense amplifiers)
to compute neural-network dot products, starting from a 160-weight network
and asking how far it scales.

**Start with [`docs/01_physics_reality_check.md`](docs/01_physics_reality_check.md).**
Some of the original assumptions don't hold for NAND, and the plan here is
built around what does.

## Main findings, in brief

* With **public commands** on a ₹200 SLC chip and a Pico you can prove:
  * analog charge storage (aborted programming),
  * **physical summation along a NAND string** (a differential, statistically
    testable experiment),
  * a bit-exact binary network whose products are formed by the sense amps.
* Runtime-input **analog dot products on the bitline** need multi-block
  sensing plus a sense-threshold trim. Those are vendor **test modes**. The
  simulator shows what you would get (M = 8 inputs per read: 95% exact
  counts). Getting access is a collaboration question, not a hardware one.
* Read-retry (read-voltage shift) is great for per-cell Vth maps and poor
  for counting. Old SLC parts don't have it. Salvaged SK hynix 1x-nm MLC
  chips do, and Linux documents how.
* At scale, the 1-bit-per-bitline readout and the 8-bit bus dominate. NAND
  is a physics and capacity platform. Speed needs a real crossbar with
  column ADCs (doc 05 has the silicon ladder).

## Layout

```
sim/                    physics model + mapping + BNN training (numpy)
  nand_physics.py       cells, ISPP + abort, string electrics (EKV), sensing
  nand_mvm.py           weight layout, exact/analog matvec, read/latency planner
  bnn.py                binarised net, noise-aware training, integer export
  demo_01..05_*.py      the questions answered by simulation
host/                   runs on your PC, same API for --sim and real hardware
  nandio.py             PicoNand (USB serial) / SimNand backends, chip presets
  nand_layer.py         binary layer stored in NAND (exact mode)
  experiments/exp01..06 bring-up -> partial program -> string sum -> Vth maps
                        -> probe -> 160-weight network on the chip
firmware/pico/          RP2040/RP2350 bit-banged ONFI sequencer (C, Pico SDK 2.x)
docs/                   01 physics check, 02 hardware/wiring/BOM, 03 layout,
                        04 step-by-step lab procedure, 05 scaling + silicon
tests/                  pytest: physics invariants + host/firmware protocol
```

## Quick start (no hardware)

```bash
cd nand-imc
pip install -r requirements.txt
python -m pytest -q tests
python sim/demo_02_string_sum.py
python host/experiments/exp06_bnn_exact.py --sim
```

With hardware, follow [`docs/04_first_experiment.md`](docs/04_first_experiment.md).
The experiment scripts take `--port /dev/ttyACM0` instead of `--sim`.

## Status

| | sim | hardware |
|---|---|---|
| firmware builds (Pico SDK 2.1.1, no warnings) | – | untested on a chip |
| host ↔ firmware protocol | tested against a firmware twin | – |
| exp01-06 | run end to end on the simulator | not yet run |

Simulator parameters are order-of-magnitude values for a planar SLC part.
exp01-04 measure the real ones; feed them back into `NandParams`.
