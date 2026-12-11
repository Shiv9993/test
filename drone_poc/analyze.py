"""Does the maleCNS branch do anything? Closed-loop test of a trained variant:
  - gate / Giant-Fiber activity when a thrown object is a real threat vs not
  - success / collision with the connectome escape path on vs switched off
  - one reasoning trace around a threat event
"""
import json, sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_drone import *

out_dir, name = sys.argv[1], sys.argv[2]
cfg = dict(w1=1.0)
width = float(name.split("_")[0][1:]); cam = "tof_only" not in name; tof = "cam_only" not in name
cdata = load_connectome(os.path.join(os.path.dirname(os.path.abspath(__file__)), "connectome_looming.npz"))
torch.set_num_threads(2)


def run(model, n, seed, collect):
    sim = Sim(n, seed); o = sim.observe(); cp, tp = o["cam"].copy(), o["tof"].copy()
    pact = np.zeros((n, 3), np.float32); h, r = model.init_state(n, "cpu")
    g_t, g_n, gf_t, gf_n, lines = [], [], [], [], []
    for t in range(MAX_STEPS):
        _, esc = sim.expert(); valid = ~sim.done
        T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float()
        with torch.no_grad():
            out, h, r = model(T(o["cam"]), T(cp), T(o["tof"]), T(tp), T(o["goal"]), T(pact), h, r)
        if collect:
            gate = out["gate"].numpy(); gf = out["dn"][:, model.conn.gf_idx].mean(1).numpy()
            m1, m0 = valid & esc, valid & ~esc
            g_t += list(gate[m1]); g_n += list(gate[m0]); gf_t += list(gf[m1]); gf_n += list(gf[m0])
            i = np.where(m1)[0]
            if len(i) and len(lines) < 12:
                lines.append(explain(out, int(i[0]), t) + f"  [env {int(i[0])}, expert says THREAT]")
        a = out["act"].numpy() * ACT_SCALE
        cp, tp = o["cam"], o["tof"]; pact = (a / ACT_SCALE).astype(np.float32)
        o = sim.step(a)
        if sim.done.all(): break
    res = dict(success=float((sim.outcome == 1).mean()), collision=float((sim.outcome == 2).mean()))
    if collect:
        res.update(gate_threat=float(np.mean(g_t)) if g_t else None, gate_normal=float(np.mean(g_n)),
                   gf_threat=float(np.mean(gf_t)) if gf_t else None, gf_normal=float(np.mean(gf_n)), n_threat_steps=len(g_t))
    return res, lines


m = HybridNet(cdata, width, cam, tof, "shuffled" in name); m.load_state_dict(torch.load(os.path.join(out_dir, f"{name}.pt"), map_location="cpu")); m.eval()
on, lines = run(m, 160, 4242, True)
m.disable_escape = True
off, _ = run(m, 160, 4242, False)
res = dict(variant=name, escape_on=on, escape_off=off, threat_trace=lines)
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(out_dir, f"analysis_{name}.json"), "w"), indent=1)
