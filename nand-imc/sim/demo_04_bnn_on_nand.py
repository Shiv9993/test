"""
Demo 4 - Milestone 1 end to end, in simulation:
  characterise chip -> noise-aware training -> program weights into NAND ->
  run inference on the array -> compare with the same model on the CPU.

Model: 16 binary pixels (4x4 digits 0-3) -> 8 hidden -> 4 classes = 160 weights.

Modes:
  exact          public commands only (one page read per input, controller
                 popcount). Must agree with the CPU 100%.
  analog M=8/16  TEST-MODE multi-block sensing, M inputs summed per read by
                 Kirchhoff on the bitline, 1-bit sense amp swept over M trips.
"""
import numpy as np
from nand_physics import NandArray, NandParams
from nand_mvm import NandBinaryLayer
from bnn import load_digits_binary, train_best

p = NandParams(page_bytes=2)               # 16 bitlines are enough here
(Xtr, ytr), (Xte, yte) = load_digits_binary(thresh=6)
rng = np.random.default_rng(0)


def characterise(M, n_out=8, trials=30):
    """Measure the per-group count error on a scratch layer (chip calibration)."""
    arr = NandArray(p, seed=11)
    W = rng.choice([-1, 1], (M, n_out))
    lay = NandBinaryLayer(arr, W, slots=M)
    trips = lay.calibrate_levels()
    e = []
    for _ in range(trials):
        x = rng.choice([-1, 1], M)
        est, _ = lay.matvec_analog(x, trips)
        e.append((est - x @ W) / 2)
    return float(np.sqrt(np.mean(np.concatenate(e) ** 2)))


def run_on_nand(model, M, mode):
    arr = NandArray(p, seed=5)
    L1 = NandBinaryLayer(arr, model.W1, slots=M, block_base=0, page_base=0)
    L2 = NandBinaryLayer(arr, model.W2, slots=M, block_base=0, page_base=L1.groups)
    if mode == "analog":
        t1, t2 = L1.calibrate_levels(), L2.calibrate_levels()
    preds, reads = [], 0
    for x in Xte:
        if mode == "exact":
            d1, r1 = L1.matvec_exact(x)
            h = model.hidden(d1)
            d2, r2 = L2.matvec_exact(h)
        else:
            d1, r1 = L1.matvec_analog(x, t1)
            h = model.hidden(d1)
            d2, r2 = L2.matvec_analog(h, t2)
        reads += r1 + r2
        preds.append(model.predict_from_dots(d2))
    return np.array(preds), reads / len(Xte)


if __name__ == "__main__":
    print("chip characterisation (RMS count error per group read):")
    sig = {M: characterise(M) for M in (8, 16)}
    for M, s in sig.items():
        print(f"  M={M:2d}: {s:.2f} counts")

    print("\ntraining (5 seeds each, best on TRAIN set kept)...")
    plain = train_best(Xtr, ytr, 8, 4, epochs=200, lr=0.01, out_scale=0.5)
    # noise on dot products: 2 * count_rms * sqrt(groups)  (dot = 2*pop - n)
    M = 8
    s1 = 2 * sig[M] * np.sqrt(16 / M)
    s2 = 2 * sig[M] * np.sqrt(max(1, 8 / M))
    aware = train_best(Xtr, ytr, 8, 4, epochs=200, lr=0.01, out_scale=0.5,
                       noise_sigma=(s1, s2), p_flip=0.01)

    for name, m in (("plain", plain), ("noise-aware", aware)):
        d = m.deploy()
        cpu = d.forward_int(Xte)
        print(f"\n[{name}]  {d.n_params} weights   CPU integer accuracy {np.mean(cpu == yte):.3f}")
        for mode, Mx in (("exact", 8), ("analog", 8), ("analog", 16)):
            pr, rd = run_on_nand(d, Mx, mode)
            tag = f"{mode:6s} M={Mx:2d}" if mode == "analog" else "exact (public cmds)"
            print(f"   NAND {tag:20s} acc {np.mean(pr == yte):.3f}   "
                  f"agrees with CPU {np.mean(pr == cpu)*100:5.1f}%   reads/inference {rd:.0f}")
