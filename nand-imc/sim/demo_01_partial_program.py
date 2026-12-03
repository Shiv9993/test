"""
Demo 1 - Analog storage by interrupted (aborted) programming.

Q: Can public commands (program 0x80/0x10 + RESET 0xFF) place cells at
   intermediate threshold voltages?
Also: host-side program-and-verify ("staircase") that parks every cell just
above the read reference, using only page program + abort + page read.
This is the trick that makes Experiment 3 possible without test modes.
"""
import numpy as np
from nand_physics import NandArray, NandParams

p = NandParams(page_bytes=256)
a = NandArray(p, seed=1)
zeros = np.zeros(p.cells_per_page, np.uint8)

print("== 1a. abort time vs Vth (fresh erase each point) ==")
print(" abort_us  mean_Vth  sd_Vth  frac_read_as_0")
for t in [0, 40, 80, 120, 160, 200, 240, 280, 400]:
    a.erase(0)
    a.program(5, zeros, abort_us=t)
    v = a.blocks[0].vth[5]
    print(f"  {t:6.0f}  {v.mean():7.2f}  {v.std():6.2f}  {1 - a.read(5).mean():8.3f}")

print("\n== 1b. host-side staircase: park cells just above Vread ==")
a.erase(1)
row = 64 + 20
done = np.zeros(p.cells_per_page, bool)
t = 60.0
steps = 0
while not done.all() and steps < 400:
    data = done.astype(np.uint8)          # 1 = inhibit (already flipped)
    a.program(row, data, abort_us=t)
    done |= a.read(row) == 0
    t += 1.0                              # 1 us finer each step
    steps += 1
v = a.blocks[1].vth[20]
print(f" steps={steps}, final abort={t:.0f} us, erase cycles used=1")
print(f" Vth after staircase: mean {v.mean()*1e3:.0f} mV, sd {v.std()*1e3:.0f} mV "
      f"(normal program gives sd ~100 mV around {p.v_verify:.1f} V)")
print(" -> a tight population of 'edge' cells within a few tens of mV of the"
      " read point, made with public commands only.")
