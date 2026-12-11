"""Measure what each model variant costs per control step (15 Hz) and map that to candidate boards.

Measured here: trainable params, fixed connectome weights, MACs per step (counted analytically),
ONNX fp32 + int8 (dynamic quant) file size, single-thread onnxruntime latency on this x86 container.
Board numbers are ESTIMATES from assumed effective throughput ranges (see BOARDS) - not measured.
"""
import json, os, sys, time, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_drone import HybridNet, load_connectome, FEAT_PER_SIDE

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
cdata = load_connectome(os.path.join(os.path.dirname(os.path.abspath(__file__)), "connectome_looming.npz"))
VARIANTS = [("w1.0_both", 1.0, True, True), ("w0.5_both", 0.5, True, True), ("w0.25_both", 0.25, True, True),
            ("w0.125_both", 0.125, True, True), ("w0.25_tof_only", 0.25, False, True), ("w0.25_cam_only", 0.25, True, False)]

# effective sustained throughput for this kind of small, batch-1, recurrent net (GMAC/s, low..high) - rough assumptions
BOARDS = [
    ("STM32H743 (Cortex-M7 480MHz, 1MB RAM, 2MB flash), int8 CMSIS-NN", 0.08, 0.25, 1.0, 2.0),
    ("ESP32-S3 (2x LX7 240MHz, 512KB SRAM + 8MB PSRAM), int8 ESP-NN", 0.05, 0.3, 0.5, 16.0),
    ("Raspberry Pi Zero 2 W (4x A53 1GHz, 512MB), fp32/int8 CPU", 0.5, 2.0, 512, 512),
    ("Radxa Zero 3W (4x A55 1.6GHz, 1-8GB; NPU ~1 TOPS unused here), CPU", 1.0, 3.0, 1024, 1024),
]


class Step(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, cam, camp, tof, tofp, goal, pact, h, r):
        out, h2, r2 = self.m(cam, camp, tof, tofp, goal, pact, h, r)
        return out["act"], out["intent"], out["situ"], out["obst"], out["gate"], out["wm"], h2, r2


def count_macs(m):
    macs = {"cnn": 0, "dense": 0, "gru": 0, "connectome_dense": 0, "connectome_sparse": 0, "conn_input": 0}
    if m.use_cam:
        s = 32
        for l in m.cam_enc:
            if isinstance(l, nn.Conv2d):
                s = (s + 2 * l.padding[0] - l.kernel_size[0]) // l.stride[0] + 1
                macs["cnn"] += s * s * l.out_channels * l.in_channels * l.kernel_size[0] ** 2
            elif isinstance(l, nn.Linear):
                macs["dense"] += l.in_features * l.out_features
    mods = [m.fuse[0], m.h_act, m.h_gate, m.h_int, m.h_sit, m.h_obs, m.h_wm[0], m.conn.readout]
    if m.use_tof: mods += [x for x in m.tof_enc if isinstance(x, nn.Linear)]
    macs["dense"] += sum(l.in_features * l.out_features for l in mods)
    macs["gru"] = 3 * (m.gru.input_size * m.hid + m.hid * m.hid)
    n = m.conn.n
    macs["connectome_dense"] = 3 * n * n
    macs["connectome_sparse"] = 3 * int((m.conn.W != 0).sum())
    macs["conn_input"] = int(m.conn.in_mask.sum())
    return macs


def main():
    res = []
    torch.set_num_threads(1)
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    os.makedirs(os.path.join(OUT, "onnx"), exist_ok=True)
    for name, w, cam, tof in VARIANTS:
        m = HybridNet(cdata, w, cam, tof)
        p = os.path.join(OUT, f"{name}.pt")
        trained = os.path.exists(p)
        if trained: m.load_state_dict(torch.load(p, map_location="cpu"))
        m.eval()
        macs = count_macs(m)
        trainable = sum(x.numel() for x in m.parameters())
        win_nnz = int(macs["conn_input"]); fixed_nnz = int((m.conn.W != 0).sum())
        # deployable = trainable minus the masked-out part of Win (stored sparse)
        deploy_params = trainable - m.conn.Win.numel() + win_nnz
        B = 1
        h, r = m.init_state(B, "cpu")
        ex = (torch.rand(B, 32, 32), torch.rand(B, 32, 32), torch.rand(B, 8, 8) * 4, torch.rand(B, 8, 8) * 4,
              torch.rand(B, 4), torch.zeros(B, 3), h, r)
        f32 = os.path.join(OUT, "onnx", f"{name}.onnx"); i8 = f32.replace(".onnx", ".int8.onnx")
        torch.onnx.export(Step(m), ex, f32, input_names=["cam", "camp", "tof", "tofp", "goal", "pact", "h", "r"],
                          output_names=["act", "intent", "situ", "obst", "gate", "wm", "h2", "r2"], opset_version=17, dynamo=False)
        quantize_dynamic(f32, i8, weight_type=QuantType.QInt8)
        feeds = {k: v.numpy() for k, v in zip(["cam", "camp", "tof", "tofp", "goal", "pact", "h", "r"], ex)}
        lat = {}
        for tag, f in (("fp32", f32), ("int8", i8)):
            s = ort.InferenceSession(f, so, providers=["CPUExecutionProvider"])
            names = {i.name for i in s.get_inputs()}; feeds_ = {k: v for k, v in feeds.items() if k in names}
            for _ in range(20): s.run(None, feeds_)
            t = time.perf_counter(); N = 300
            for _ in range(N): s.run(None, feeds_)
            lat[tag] = (time.perf_counter() - t) / N * 1000
        total_dense = sum(v for k, v in macs.items() if k not in ("connectome_sparse",))
        total_sparse = total_dense - macs["connectome_dense"] + macs["connectome_sparse"]
        # activation RAM (fp32): recurrent state + biggest layer pair (conv1 out + conv2 out) + inputs
        c1 = m.cam_enc[0].out_channels if cam else 0
        act_kb = (m.hid + m.conn.n * 2 + (2 * 32 * 32 + c1 * 16 * 16 * 2 if cam else 0) + 4 * 64) * 4 / 1024
        row = dict(name=name, trained=trained, width=w, cam=cam, tof=tof, trainable_params=trainable, deploy_params=deploy_params,
                   connectome_fixed_edges=fixed_nnz, macs=macs, macs_total_dense_connectome=total_dense,
                   macs_total_sparse_connectome=total_sparse, int8_weights_kb=round(deploy_params / 1024, 1),
                   onnx_fp32_kb=round(os.path.getsize(f32) / 1024), onnx_int8_kb=round(os.path.getsize(i8) / 1024),
                   x86_1thread_ms=lat, activation_ram_kb=round(act_kb, 1))
        est = []
        for bname, lo, hi, ram_mb, flash_mb in BOARDS:
            mcu = "STM32" in bname or "ESP32" in bname
            mm = total_sparse if mcu else total_dense
            ms_hi = mm / (lo * 1e9) * 1000; ms_lo = mm / (hi * 1e9) * 1000
            # MCU: int8 weights live in flash, activations in RAM. Linux SBC: everything in RAM.
            fits = (deploy_params / 1024 / 1024 < flash_mb * 0.8 and act_kb / 1024 < ram_mb * 0.6) if mcu else \
                   (deploy_params * 4 / 1024 / 1024 < ram_mb * 0.5)
            est.append(dict(board=bname, ms_range=[round(ms_lo, 1), round(ms_hi, 1)], hz_worst=round(1000 / ms_hi, 1), fits_memory=bool(fits)))
        row["board_estimates"] = est
        res.append(row)
        print(f"{name:16s} trained={trained} params={trainable:>9,} deploy={deploy_params:>9,} MACs(dense conn)={total_dense / 1e6:6.2f}M "
              f"MACs(sparse conn)={total_sparse / 1e6:6.2f}M int8={row['int8_weights_kb']:7.1f}KB x86 fp32={lat['fp32']:.2f}ms int8={lat['int8']:.2f}ms")
        for e in est:
            print(f"     {e['board'][:40]:40s} {e['ms_range'][0]:7.1f}-{e['ms_range'][1]:7.1f} ms  worst {e['hz_worst']:6.1f} Hz  mem_ok={e['fits_memory']}")
    json.dump(res, open(os.path.join(OUT, "profile.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
