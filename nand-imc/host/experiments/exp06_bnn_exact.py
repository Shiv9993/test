"""
Experiment 6 - Milestone 1 on the chip: a 160-weight binary network whose
weights live in NAND cells and whose products are formed by the sense amps,
checked against the same network on the CPU.

  16 binary pixels (4x4 digits 0-3) -> 8 hidden (sign) -> 4 classes

Mode: EXACT (public commands). Each input selects block A or B, the page
read returns XNOR(x_i, W_i,:) for all outputs at once (all bitlines sense
in parallel), the Pico/host adds the bits. Agreement with the CPU must be
100%; anything less is a hardware fault (bit errors) and is reported.

The analog in-array SUM needs multi-block sensing (test mode) and is not
attempted here; see sim/demo_04 for what it would add.

Run:  python exp06_bnn_exact.py --sim
      python exp06_bnn_exact.py --port /dev/ttyACM0 --first-block 200
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "sim"))
from nandio import add_backend_args, open_backend  # noqa: E402
from nand_layer import BackendBinaryLayer  # noqa: E402
from bnn import load_digits_binary, train_best  # noqa: E402


def pick_good_blocks(nand, start, n):
    out, b = [], start
    while len(out) < n:
        if not nand.is_factory_bad(b):
            out.append(b)
        b += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    add_backend_args(ap)
    ap.add_argument("--first-block", type=int, default=None, help="default 200 (8 with --sim)")
    ap.add_argument("--slots", type=int, default=8)
    a = ap.parse_args()
    nand = open_backend(a)

    (Xtr, ytr), (Xte, yte) = load_digits_binary(thresh=6)
    print("training 16-8-4 BNN on the PC...")
    model = train_best(Xtr, ytr, 8, 4, epochs=200, lr=0.01, out_scale=0.5).deploy()
    cpu = model.forward_int(Xte)
    print(f"  CPU integer model: {model.n_params} weights, test accuracy {np.mean(cpu == yte):.3f}")

    first = a.first_block if a.first_block is not None else (8 if a.sim else 200)
    blocks = pick_good_blocks(nand, first, 2 * a.slots)
    print(f"programming weights into blocks {blocks} ...")
    L1 = BackendBinaryLayer(nand, model.W1, a.slots, blocks, page_base=0)
    L2 = BackendBinaryLayer(nand, model.W2, a.slots, blocks, page_base=L1.groups, erase=False)
    bad = L1.verify() + L2.verify()
    print(f"  read-back check: {bad} wrong weight bits")

    t0 = time.time()
    preds, mism = [], 0
    for x in Xte:
        d1 = L1.matvec_exact(x)
        h = model.hidden(d1)
        d2 = L2.matvec_exact(h)
        mism += int((d1 != x @ model.W1).any() or (d2 != h @ model.W2).any())
        preds.append(model.predict_from_dots(d2))
    dt = (time.time() - t0) / len(Xte)
    preds = np.array(preds)
    print(f"\nNAND accuracy {np.mean(preds == yte):.3f} | agreement with CPU "
          f"{np.mean(preds == cpu) * 100:.1f}% | dot-product mismatches {mism}/{len(Xte)}")
    print(f"reads per inference {L1.n_in + L2.n_in} | wall time {dt * 1e3:.2f} ms/inference"
          f" ({'SIMULATOR time, not hardware' if a.sim else 'host USB round-trips included'})")


if __name__ == "__main__":
    main()
