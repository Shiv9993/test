# 04 · Step-by-step: from simulation to the first in-chip physics result

Every step has a pass criterion. Don't move on until it passes.

## Step 0: simulate (cost ₹0, about 5 minutes)

```bash
cd nand-imc
pip install -r requirements.txt
python -m pytest -q tests
cd sim
python demo_01_partial_program.py
python demo_02_string_sum.py
python demo_03_count_readout.py
python demo_05_scaling.py
python demo_04_bnn_on_nand.py
```

`demo_04_bnn_on_nand.py` takes about 2 minutes.

Then rehearse every hardware experiment against the simulator. The commands
are identical to the hardware ones apart from `--sim`:

```bash
cd ../host/experiments
for e in exp05_probe exp01_bringup exp02_partial_program exp03_string_sum exp04_vref_sweep exp06_bnn_exact; do python $e.py --sim; done
```

**Pass:** tests green, and exp03 on `--sim` prints a source-side CI
entirely below zero with a drain-side CI near zero.

## Step 1: build and flash the firmware

```bash
git clone --depth 1 -b 2.1.1 https://github.com/raspberrypi/pico-sdk ~/pico-sdk
```

```bash
cd ~/pico-sdk && git submodule update --init lib/tinyusb
```

```bash
export PICO_SDK_PATH=~/pico-sdk
```

```bash
cd nand-imc/firmware/pico && mkdir -p build && cd build && cmake .. && make -j
```

Hold BOOTSEL, plug the Pico in, and copy `nandpico.uf2` onto the RPI-RP2
drive. For a Pico 2, add `-DPICO_BOARD=pico2` to the `cmake` command.

**Pass:** in a serial terminal, `PING` returns `OK nandpico 1 clk=...`.

## Step 2: wiring check, chip out, then chip in

Wire as in `02_hardware.md`, without the chip at first.

* `PINS` with the chip out should return `pullup=FF pulldown=00 rb=1`.
  Any other value means a short or open on that data bit.
* Insert the chip and check that `PINS` returns the same.

## Step 3: identify the chip (read-only)

```bash
python exp05_probe.py --port /dev/ttyACM0
```

Keep `results/exp05_probe.txt` with the chip.

**Pass:** a sensible maker byte and an `ONFI` signature on W29N01/MT29F1G08.
If you see all `FF`, check power, CE#, the R/B# pull-up, and WE#/RE#
swapped.

## Step 4: digital bring-up

```bash
python exp01_bringup.py --port /dev/ttyACM0 --chip w29n01hv --block 10
```

**Pass:** ONFI geometry matches the preset, erase leaves all bytes `FF`,
4 random pages read back with ≤ 2 bit errors, and tPROG is a few hundred
µs. If you get many errors, increase the firmware `STROBE` (e.g.
`STROBE 30`) and shorten the wires.

## Step 5: analog storage (partial programming)

```bash
python exp02_partial_program.py --port /dev/ttyACM0 --block 20 --tmax 600
```

Set `--tmax` to about 1.5× the tPROG you measured in Step 4.

**Pass:**
* (a) The fraction of programmed cells rises **smoothly** from 0 to 1 over
  a window of tens to hundreds of µs, not as a step. That shows charge
  stored at intermediate levels.
* (b) The per-cell flip-time histogram is broad and unimodal. Its spread is
  the cell-to-cell programming-speed variation.

If (a) is a step at a single time, the chip ignores RESET during program
(rare). Try a different part.

## Step 6: the physics proof (summation along the string)

```bash
python exp03_string_sum.py --port /dev/ttyACM0 --blocks 30 31 --reads 32
```

What happens:

1. In block 30, every cell of word line 32 is parked at the read edge by
   host-side aborted programming.
2. Neighbour word lines are programmed one at a time on alternate bytes
   only (A columns), never on WL 31/33 (coupling).
3. After each neighbour, the edge row is read 32 times.
4. The script compares P1 on A columns with P1 on B columns.

Block 31 repeats this on the drain side.

**Pass (the milestone):**
* The **source-side** slope of `P1(A) − P1(B)` versus k has a 95% CI
  entirely below zero.
* The **drain-side** slope is much smaller (CI overlapping zero, or
  ≥ 5× smaller in magnitude).
* This reproduces on a second block pair and on a second chip.

Then run the controls:
* A third block with A/B roles swapped, to rule out column bias.
* A re-read after 1 hour, to rule out charge loss.

Why this counts as "the chip computed a sum": the only thing that differs
between A and B columns is how many programmed cells sit in series with the
edge cell. The read outcome tracks that number roughly linearly, and only
from the side where Ohm's law predicts it should. Write it up with the CSV
from `results/`.

## Step 7: milestone 1 on silicon (exact mode)

```bash
python exp06_bnn_exact.py --port /dev/ttyACM0 --first-block 200
```

**Pass:** read-back finds 0 wrong weight bits, agreement with the CPU is
100%, and accuracy is about 0.74 (the ceiling for 4×4 binarised digits is
about 0.78).

## Step 8 (optional, Level 1): Vth maps

On a salvaged SK hynix 1x-nm MLC, first back up the read-retry table:

```bash
python exp05_probe.py --port /dev/ttyACM0 --chip <preset> --backup-otp
```

Then sweep one read-level register:

```bash
python exp04_vref_sweep.py --port /dev/ttyACM0 --chip <preset> --hynix-reg CC --values 0x00 0x08 0x10 ... --prepare
```

For `<preset>`, add a geometry to `GEOMETRIES` in `nandio.py` using the
values from the probe's JEDEC parameter page. This turns the 1-bit sense
amp into a per-cell voltmeter. Use it to verify exp02's analog levels, and
to measure read disturb and retention drift.

## What comes after

* Level 2 (runtime-input analog dot products on the bitline) needs
  multi-block sensing. Take the Step 6 data to a group or vendor that has
  test-mode access.
* In parallel, build Level 2′: a small resistor or MOSFET crossbar on a
  PCB, with a Pico ADC per column via a multiplexer. It proves I = G·V and
  Kirchhoff summation with *runtime* inputs in a weekend. It is also the
  first rung of the silicon ladder in 05.
