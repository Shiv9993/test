"""Hybrid autonomous-drone PoC: maleCNS looming/escape circuit + small trained goal network.

Rough by design: the goal is to size compute and sensors, not to fly well.

  * Simulator: 2.5D room (fixed altitude, the flight controller holds height), static pillars of
    different heights + "thrown" moving obstacles. Sensors match the proposed hardware:
      - VL53L7CX-like 8x8 ToF, ~64 deg FOV, 3.5 m max range, noisy
      - wide mono global-shutter camera downsampled to 32x32, 140 x 90 deg FOV
      - goal position relative to the drone (from odometry / VIO)
    Control at 15 Hz (the ToF's 8x8 rate). Actions = body velocity (vx, vy) + yaw rate,
    i.e. setpoints you would send to ArduPilot/PX4 over MAVLink.
  * Expert: privileged planner (wavefront field on the true map + dodge rule for moving obstacles).
  * Model: fixed-wiring connectome branch (866 neurons, real maleCNS v0.9 synapse counts) feeding a
    small CNN+GRU goal network; a learned gate mixes the escape command with the goal command.
    Heads decode "what is happening" (situation), "what I'm doing" (intent), the nearest obstacle,
    and predict the next ToF frame (a tiny world model).
  * Training: behaviour cloning + DAgger, several widths (structured shrinking) and a sensor ablation.
"""
import argparse, base64, io, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------------- config
L = 12.0            # room size (m)
Z0 = 1.0            # flight altitude (m)
CEIL = 3.0
DT = 1.0 / 15.0
DRONE_R = 0.15
N_STATIC = 16
N_DYN = 2
TOF_N, TOF_FOV, TOF_MAX = 8, math.radians(64), 3.5
CAM_W, CAM_H, CAM_HFOV, CAM_VFOV = 32, 32, math.radians(140), math.radians(90)
ACT_SCALE = np.array([2.0, 1.0, 2.5], np.float32)   # vx, vy (m/s), yaw rate (rad/s)
MAX_STEPS = 450                                      # 30 s
GRID = 0.2
G = int(L / GRID)
INTENTS = ["cruise to goal", "detour left", "detour right", "escape / dodge", "arrive / slow"]
SITU = ["obstacle ahead", "obstacle left", "obstacle right", "object approaching", "goal in view", "goal near"]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------------- simulator
class Sim:
    def __init__(self, n, seed=0):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.tof_az = np.linspace(-TOF_FOV / 2, TOF_FOV / 2, TOF_N)
        self.tof_el = np.linspace(TOF_FOV / 2, -TOF_FOV / 2, TOF_N)
        self.cam_az = np.linspace(-CAM_HFOV / 2, CAM_HFOV / 2, CAM_W)
        self.cam_el = np.linspace(CAM_VFOV / 2, -CAM_VFOV / 2, CAM_H)
        self.reset()

    # -- world generation
    def reset(self):
        n, r = self.n, self.rng
        M = N_STATIC + N_DYN
        self.cx = r.uniform(0.8, L - 0.8, (n, M)); self.cy = r.uniform(0.8, L - 0.8, (n, M))
        self.cr = r.uniform(0.2, 0.55, (n, M)); self.ch = np.where(r.random((n, M)) < 0.7, CEIL, r.uniform(0.5, 1.6, (n, M)))
        self.alb = r.uniform(0.3, 1.0, (n, M))
        self.cr[:, N_STATIC:] = r.uniform(0.25, 0.4, (n, N_DYN)); self.ch[:, N_STATIC:] = CEIL
        self.vx_o = np.zeros((n, M)); self.vy_o = np.zeros((n, M))
        self.cx[:, N_STATIC:] = -10; self.cy[:, N_STATIC:] = -10      # parked off-map until thrown
        self.next_throw = r.uniform(1.5, 4.0, n)
        self.p = self._free_points(r, 0.8); self.goal = self._free_points(r, 0.6)
        far = np.linalg.norm(self.goal - self.p, axis=1) < 5.0
        for _ in range(30):
            if not far.any(): break
            self.goal[far] = self._free_points(r, 0.6)[far]
            far = np.linalg.norm(self.goal - self.p, axis=1) < 5.0
        self.psi = r.uniform(-np.pi, np.pi, n)
        self.v = np.zeros((n, 3))           # body vx, vy, yaw rate (actual)
        self.t = np.zeros(n, int)
        self.done = np.zeros(n, bool); self.outcome = np.zeros(n, int)  # 1 success, 2 collision, 3 timeout
        self._build_field()
        self.prev_cam = None; self.prev_tof = None
        return self.observe()

    def _free_points(self, r, margin):
        pts = r.uniform(1.0, L - 1.0, (self.n, 2))
        for _ in range(50):
            d = np.hypot(self.cx[:, :N_STATIC] - pts[:, :1], self.cy[:, :N_STATIC] - pts[:, 1:]) - self.cr[:, :N_STATIC]
            bad = ((d < margin) & (self.ch[:, :N_STATIC] > Z0 - 0.1)).any(1)
            if not bad.any(): break
            pts[bad] = r.uniform(1.0, L - 1.0, (bad.sum(), 2))
        return pts

    def _build_field(self):
        """Wavefront distance-to-goal on an inflated occupancy grid (privileged, for the expert)."""
        n = self.n
        g = (np.arange(G) + 0.5) * GRID
        X, Y = np.meshgrid(g, g, indexing="ij")
        occ = np.zeros((n, G, G), bool)
        infl = DRONE_R + 0.3
        for k in range(N_STATIC):
            tall = self.ch[:, k] > Z0 - 0.1
            d = np.hypot(X[None] - self.cx[:, k, None, None], Y[None] - self.cy[:, k, None, None])
            occ |= (d < (self.cr[:, k] + infl)[:, None, None]) & tall[:, None, None]
        occ |= (X < infl)[None] | (X > L - infl)[None] | (Y < infl)[None] | (Y > L - infl)[None]
        INF = 1e6
        f = np.full((n, G, G), INF)
        gi = np.clip((self.goal / GRID).astype(int), 0, G - 1)
        f[np.arange(n), gi[:, 0], gi[:, 1]] = 0
        occ[np.arange(n), gi[:, 0], gi[:, 1]] = False
        sh = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        for _ in range(400):
            pad = np.pad(f, ((0, 0), (1, 1), (1, 1)), constant_values=INF)
            best = f.copy()
            for dx, dy, c in sh:
                best = np.minimum(best, pad[:, 1 + dx:1 + dx + G, 1 + dy:1 + dy + G] + c)
            best[occ] = INF
            if np.array_equal(best, f): break
            f = best
        self.field = f; self.occ = occ

    def _field_at(self, pts):  # pts (n, K, 2)
        i = np.clip((pts / GRID).astype(int), 0, G - 1)
        return self.field[np.arange(self.n)[:, None], i[..., 0], i[..., 1]]

    # -- rendering (shared by ToF and camera)
    def _render(self, az, el):
        n = self.n
        th = self.psi[:, None] + az[None]                      # (n, R)
        dx, dy = np.cos(th), np.sin(th)
        fx = self.cx[:, None, :] - self.p[:, None, 0:1]; fy = self.cy[:, None, :] - self.p[:, None, 1:2]   # (n,1,M)
        tca = fx * dx[..., None] + fy * dy[..., None]           # (n,R,M)
        d2 = fx ** 2 + fy ** 2 - tca ** 2
        r2 = self.cr[:, None, :] ** 2
        thc = np.sqrt(np.maximum(r2 - d2, 0))
        tc = np.where((d2 < r2) & (tca - thc > 0), tca - thc, np.inf)
        tan_e = np.tan(el)[None, :, None, None]                 # (1,C,1,1)
        zh = Z0 + tc[:, None] * tan_e                           # (n,C,R,M)
        ok = (zh >= 0) & (zh <= self.ch[:, None, None, :])
        to = np.where(ok, tc[:, None], np.inf)
        k = to.argmin(-1); t_obs = np.take_along_axis(to, k[..., None], -1)[..., 0]   # (n,C,R)
        # walls / floor / ceiling
        px, py = self.p[:, 0:1], self.p[:, 1:2]
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(dx > 0, (L - px) / dx, np.where(dx < 0, -px / dx, np.inf))
            ty = np.where(dy > 0, (L - py) / dy, np.where(dy < 0, -py / dy, np.inf))
        tw = np.minimum(tx, ty)[:, None, :]                     # (n,1,R)
        te = np.tan(el)[None, :, None]
        zw = Z0 + tw * te
        with np.errstate(divide="ignore"):
            t_floor = np.where(te < 0, Z0 / -te, np.inf); t_ceil = np.where(te > 0, (CEIL - Z0) / te, np.inf)
        t_bg = np.where((zw >= 0) & (zw <= CEIL), tw, np.minimum(t_floor, t_ceil))
        t_bg = np.broadcast_to(t_bg, t_obs.shape)
        hit_obs = t_obs < t_bg
        t = np.where(hit_obs, t_obs, t_bg)
        # texture
        hx = px[:, None] + t * dx[:, None]; hy = py[:, None] + t * dy[:, None]
        ccx = np.take_along_axis(np.broadcast_to(self.cx[:, None, None], to.shape), k[..., None], -1)[..., 0]
        ccy = np.take_along_axis(np.broadcast_to(self.cy[:, None, None], to.shape), k[..., None], -1)[..., 0]
        alb = np.take_along_axis(np.broadcast_to(self.alb[:, None, None], to.shape), k[..., None], -1)[..., 0]
        tex_o = alb * (0.75 + 0.25 * np.sign(np.sin(6 * np.arctan2(hy - ccy, hx - ccx))))
        is_wall = (zw >= 0) & (zw <= CEIL)
        is_wall = np.broadcast_to(is_wall, t.shape)
        tex_w = 0.55 + 0.15 * np.sign(np.sin((hx + hy) / 0.4 * np.pi))
        tex_f = np.where(te < 0, 0.25 + 0.2 * ((np.floor(hx / 0.5) + np.floor(hy / 0.5)) % 2), 0.9)
        tex = np.where(hit_obs, tex_o, np.where(is_wall, tex_w, tex_f))
        return t, tex

    def observe(self):
        n, r = self.n, self.rng
        th, _ = self._render(self.tof_az, self.tof_el)
        rng_ = th / np.cos(self.tof_el)[None, :, None]
        rng_ = rng_ * (1 + 0.03 * r.standard_normal(rng_.shape))
        tof = np.where(rng_ > TOF_MAX, 4.0, rng_).astype(np.float32)
        tc, tex = self._render(self.cam_az, self.cam_el)
        cam = np.clip(tex / (1 + 0.08 * tc) + 0.02 * r.standard_normal(tc.shape), 0, 1).astype(np.float32)
        rel = self.goal - self.p
        dist = np.hypot(rel[:, 0], rel[:, 1]); bear = wrap(np.arctan2(rel[:, 1], rel[:, 0]) - self.psi)
        goal = np.stack([np.minimum(dist, 10) / 10, np.cos(bear), np.sin(bear), (dist < 1.0).astype(float)], 1).astype(np.float32)
        self._last = dict(tof=tof, cam=cam, goal=goal, dist=dist, bear=bear, cam_t=tc)
        return self._last

    # -- expert (privileged)
    def expert(self):
        n = self.n
        o = self._last
        K = 24
        ang = np.linspace(-np.pi, np.pi, K, endpoint=False)
        best_val = np.full(n, np.inf); best_dir = self.psi.copy()
        for R_ in (0.6, 1.0):
            pts = self.p[:, None] + R_ * np.stack([np.cos(ang), np.sin(ang)], -1)[None]
            vals = self._field_at(pts) + 0.0
            # penalise turning away from current heading a little (smoothness)
            vals = vals + 0.3 * np.abs(wrap(ang[None] - self.psi[:, None]))
            i = vals.argmin(1); v = vals[np.arange(n), i]
            upd = v < best_val - 1e-9
            best_val[upd] = v[upd]; best_dir[upd] = ang[i[upd]]
        stuck = best_val >= 1e5
        best_dir = np.where(stuck, np.arctan2(self.goal[:, 1] - self.p[:, 1], self.goal[:, 0] - self.p[:, 0]), best_dir)
        e = wrap(best_dir - self.psi)
        # true forward clearance from the camera depth (centre columns, horizon rows)
        ct = o["cam_t"][:, CAM_H // 2 - 4:CAM_H // 2 + 4, CAM_W // 2 - 4:CAM_W // 2 + 4].min((1, 2))
        speed = 1.6 * np.clip((ct - 0.4) / 1.2, 0.15, 1.0) * np.clip(np.cos(e), 0, 1) ** 2
        speed = np.minimum(speed, 0.6 * o["dist"] + 0.1)
        act = np.stack([speed * np.cos(e) + 0.0, 0.6 * speed * np.sin(e), np.clip(3.0 * e, -2.5, 2.5)], 1)
        # dodge rule for moving obstacles (the "escape reflex" the connectome branch should cover)
        esc = np.zeros(n, bool)
        vw = self._vel_world()
        for k in range(N_STATIC, N_STATIC + N_DYN):
            qx = self.cx[:, k] - self.p[:, 0]; qy = self.cy[:, k] - self.p[:, 1]
            ux = self.vx_o[:, k] - vw[:, 0]; uy = self.vy_o[:, k] - vw[:, 1]
            uu = ux ** 2 + uy ** 2 + 1e-6
            ts = -(qx * ux + qy * uy) / uu
            mx, my = qx + ux * ts, qy + uy * ts
            miss = np.hypot(mx, my)
            threat = (ts > 0) & (ts < 1.3) & (miss < self.cr[:, k] + 0.7) & (np.hypot(qx, qy) < 4.5)
            # dodge perpendicular to relative motion, away from the closest-approach point
            sx, sy = -uy, ux
            sgn = np.where(sx * (-mx) + sy * (-my) >= 0, 1.0, -1.0)
            sx, sy = sgn * sx / np.sqrt(uu), sgn * sy / np.sqrt(uu)
            c, s = np.cos(self.psi), np.sin(self.psi)
            bx, by = c * sx + s * sy, -s * sx + c * sy
            act[threat, 0] = 1.6 * bx[threat]; act[threat, 1] = np.clip(1.6 * by[threat], -1, 1); act[threat, 2] = 0
            esc |= threat
        act = np.clip(act, -ACT_SCALE * np.array([0.25, 1, 1]), ACT_SCALE)
        return act.astype(np.float32), esc

    def _vel_world(self):
        c, s = np.cos(self.psi), np.sin(self.psi)
        return np.stack([c * self.v[:, 0] - s * self.v[:, 1], s * self.v[:, 0] + c * self.v[:, 1]], 1)

    def labels(self, act, esc):
        o = self._last
        n = self.n
        # nearest obstacle in body frame (all obstacles + walls approx via ToF)
        dx = self.cx - self.p[:, :1]; dy = self.cy - self.p[:, 1:]
        d = np.hypot(dx, dy) - self.cr
        d = np.where(self.ch > Z0 - 0.1, d, np.inf)
        k = d.argmin(1); dm = d[np.arange(n), k]
        ang = wrap(np.arctan2(dy[np.arange(n), k], dx[np.arange(n), k]) - self.psi)
        wall = np.stack([self.p[:, 0], L - self.p[:, 0], self.p[:, 1], L - self.p[:, 1]], 1)
        wa = wrap(np.array([np.pi, 0, -np.pi / 2, np.pi / 2])[None] - self.psi[:, None])
        wk = wall.argmin(1); wd = wall[np.arange(n), wk] - 0.0
        use_w = wd < dm
        dm = np.where(use_w, wd, dm); ang = np.where(use_w, wa[np.arange(n), wk], ang)
        near = dm < 1.0
        situ = np.stack([near & (np.abs(ang) < 0.6), near & (ang >= 0.6) & (ang < 2.0), near & (ang <= -0.6) & (ang > -2.0),
                         esc, (np.abs(o["bear"]) < CAM_HFOV / 2) & self._los(), o["dist"] < 1.0], 1).astype(np.float32)
        intent = np.where(esc, 3, np.where(o["dist"] < 1.0, 4, np.where(act[:, 2] > 0.6, 1, np.where(act[:, 2] < -0.6, 2, 0))))
        obst = np.stack([np.cos(ang), np.sin(ang), np.minimum(dm, 4.0) / 4.0], 1).astype(np.float32)
        return situ, intent.astype(np.int64), obst

    def _los(self):
        t = np.linspace(0.05, 0.95, 20)
        pts = self.p[:, None] + t[None, :, None] * (self.goal - self.p)[:, None]
        i = np.clip((pts / GRID).astype(int), 0, G - 1)
        return ~self.occ[np.arange(self.n)[:, None], i[..., 0], i[..., 1]].any(1)

    # -- dynamics
    def step(self, act):
        n, r = self.n, self.rng
        act = np.clip(act, -ACT_SCALE, ACT_SCALE)
        alive = ~self.done
        self.v = self.v + (act - self.v) * np.array([0.35, 0.35, 0.6])
        vw = self._vel_world()
        self.p = self.p + vw * DT * alive[:, None]
        self.psi = wrap(self.psi + self.v[:, 2] * DT * alive)
        # moving obstacles: thrown toward the drone from 3.5-5 m away
        self.t += alive
        tt = self.t * DT
        throw = alive & (tt > self.next_throw)
        if throw.any():
            k = N_STATIC + r.integers(0, N_DYN, n)
            a = r.uniform(-np.pi, np.pi, n); R_ = r.uniform(3.5, 5.0, n)
            sx = np.clip(self.p[:, 0] + R_ * np.cos(a), 0.5, L - 0.5); sy = np.clip(self.p[:, 1] + R_ * np.sin(a), 0.5, L - 0.5)
            aim = self.p + r.normal(0, 0.3, (n, 2))
            dvx, dvy = aim[:, 0] - sx, aim[:, 1] - sy; nn_ = np.hypot(dvx, dvy) + 1e-6
            sp = r.uniform(1.2, 2.2, n)
            idx = np.where(throw)[0]
            self.cx[idx, k[idx]] = sx[idx]; self.cy[idx, k[idx]] = sy[idx]
            self.vx_o[idx, k[idx]] = sp[idx] * dvx[idx] / nn_[idx]; self.vy_o[idx, k[idx]] = sp[idx] * dvy[idx] / nn_[idx]
            self.next_throw[idx] = tt[idx] + r.uniform(3.0, 6.0, len(idx))
        self.cx += self.vx_o * DT; self.cy += self.vy_o * DT
        gone = (self.cx < -0.5) | (self.cx > L + 0.5) | (self.cy < -0.5) | (self.cy > L + 0.5)
        gone[:, :N_STATIC] = False
        self.vx_o[gone] = 0; self.vy_o[gone] = 0; self.cx[gone] = -10; self.cy[gone] = -10
        # termination
        d = np.hypot(self.cx - self.p[:, :1], self.cy - self.p[:, 1:]) - self.cr
        hit = ((d < DRONE_R) & (self.ch > Z0 - 0.05)).any(1)
        hit |= (self.p < DRONE_R).any(1) | (self.p > L - DRONE_R).any(1)
        succ = np.hypot(*(self.goal - self.p).T) < 0.4
        tout = self.t >= MAX_STEPS
        new = alive & (hit | succ | tout)
        self.outcome[new] = np.where(hit[new], 2, np.where(succ[new], 1, 3))
        self.done |= new
        return self.observe()


# ----------------------------------------------------------------------------------- model
class ConnectomeBranch(nn.Module):
    """Rate model on the real maleCNS looming/escape sub-circuit.

    Fixed: which neuron connects to which, synapse counts, sign (all cholinergic here -> excitatory).
    Learned: input map from retinotopic looming features to VPNs (ipsilateral hemifield only),
    per-type gain/threshold, a global divisive inhibition, and a DN -> escape-command readout.
    """

    def __init__(self, cdata, n_feat_per_side, shuffle=False):
        super().__init__()
        types = list(cdata["type"]); sides = list(cdata["side"])
        n = len(types)
        self.utypes = sorted(set(types))
        tix = torch.tensor([self.utypes.index(t) for t in types])
        self.register_buffer("tix", tix)
        W = torch.zeros(n, n)
        post = np.array(cdata["post"])
        if shuffle:   # control: same edges/weights/out-degree, targets randomly reassigned (destroys LPLC2/LC4->GF etc.)
            post = np.random.default_rng(123).permutation(post)
        W[torch.tensor(post).long(), torch.tensor(cdata["pre"]).long()] = torch.tensor(cdata["w"] * cdata["sign"][cdata["pre"]])
        W = W / (W.abs().sum(1, keepdim=True) + 1.0)       # normalise inputs per postsynaptic neuron
        self.register_buffer("W", W)
        vpn = torch.tensor([t in set(cdata["vpn_types"]) for t in types])
        dn = torch.tensor([t in set(cdata["dn_types"]) for t in types])
        self.register_buffer("vpn", vpn.float()); self.dn_idx = torch.where(dn)[0].tolist()
        right = torch.tensor([s == "R" for s in sides]).float()
        F_ = n_feat_per_side
        # mask: left-side neurons get left-hemifield features, right-side the right (ipsilateral eye)
        m = torch.zeros(n, 2 * F_)
        m[:, :F_] = (vpn * (1 - right))[:, None]; m[:, F_:] = (vpn * right)[:, None]
        self.register_buffer("in_mask", m)
        self.Win = nn.Parameter(torch.rand(n, 2 * F_) * 0.05)
        nt = len(self.utypes)
        self.gain = nn.Parameter(torch.ones(nt) * 1.5); self.thr = nn.Parameter(torch.zeros(nt))
        self.inh = nn.Parameter(torch.tensor(0.05)); self.leak = nn.Parameter(torch.tensor(0.0))
        self.n = n; self.n_dn = len(self.dn_idx)
        self.readout = nn.Linear(self.n_dn, 3)
        self.gf_idx = [i for i, d in enumerate(self.dn_idx) if types[d] == "DNp01"]

    def forward(self, feat, r):  # feat (B, 2F), r (B, n)
        u = feat @ (F.relu(self.Win) * self.in_mask).t()
        g = self.gain[self.tix]; th = self.thr[self.tix]
        a = torch.sigmoid(self.leak)
        for _ in range(3):
            rec = r @ self.W.t()
            x = F.relu(u + g * rec - th)
            x = x / (1 + F.softplus(self.inh) * x.sum(1, keepdim=True) / 50)
            r = (1 - a) * r + a * x
        dn = r[:, self.dn_idx]
        return torch.tanh(self.readout(dn)), dn, r


def looming_features(cam, cam_prev, tof, tof_prev, use_cam, use_tof):
    """Fly-like front end -> per-hemifield retinotopic features (4x4 grid per half per channel)."""
    B = cam.shape[0]
    feats_l, feats_r = [], []
    if use_cam:
        d = (cam - cam_prev).abs()
        # Hassenstein-Reichardt correlator along azimuth (motion energy), outward vs inward
        hr = cam_prev[..., :-1] * cam[..., 1:] - cam_prev[..., 1:] * cam[..., :-1]
        hr = F.pad(hr, (0, 1))
        for ch in (d, F.relu(hr), F.relu(-hr)):
            p = F.avg_pool2d(ch[:, None], (CAM_H // 4, CAM_W // 8))[:, 0]          # (B,4,8)
            feats_l.append(p[..., :4].reshape(B, -1)); feats_r.append(p[..., 4:].reshape(B, -1))
    else:
        z = torch.zeros(B, 16, device=cam.device)
        feats_l += [z] * 3; feats_r += [z] * 3
    if use_tof:
        loom = F.relu(tof_prev - tof) * 4.0                                # approach speed proxy
        prox = F.relu(1 - tof / 1.5)
        for ch in (loom, prox):
            p = F.avg_pool2d(ch[:, None], (TOF_N // 4, TOF_N // 8))[:, 0]
            feats_l.append(p[..., :4].reshape(B, -1)); feats_r.append(p[..., 4:].reshape(B, -1))
    else:
        z = torch.zeros(B, 16, device=cam.device)
        feats_l += [z] * 2; feats_r += [z] * 2
    # camera azimuth: column 0 = left (positive az is left in our convention -> flip)
    return torch.cat([torch.cat(feats_r, 1), torch.cat(feats_l, 1)], 1)    # left neurons get [:F]


FEAT_PER_SIDE = 16 * 5


class HybridNet(nn.Module):
    def __init__(self, cdata, width=1.0, use_cam=True, use_tof=True, shuffle=False):
        super().__init__()
        self.use_cam, self.use_tof = use_cam, use_tof
        c1, c2, c3 = max(4, int(16 * width)), max(4, int(32 * width)), max(8, int(64 * width))
        hid = max(32, int(512 * width)); self.hid = hid
        self.conn = ConnectomeBranch(cdata, FEAT_PER_SIDE, shuffle)
        if use_cam:
            self.cam_enc = nn.Sequential(nn.Conv2d(2, c1, 5, 2, 2), nn.ReLU(), nn.Conv2d(c1, c2, 3, 2, 1), nn.ReLU(),
                                         nn.Conv2d(c2, c3, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(c3 * 16, int(256 * width) or 8), nn.ReLU())
            ce = int(256 * width) or 8
        else:
            ce = 0
        if use_tof:
            te = max(16, int(128 * width))
            self.tof_enc = nn.Sequential(nn.Linear(128, te), nn.ReLU(), nn.Linear(te, te), nn.ReLU())
        else:
            te = 0
        fin = ce + te + 4 + 3 + self.conn.n_dn
        self.fuse = nn.Sequential(nn.Linear(fin, hid), nn.ReLU())
        self.gru = nn.GRUCell(hid, hid)
        self.h_act = nn.Linear(hid, 3); self.h_gate = nn.Linear(hid, 1); self.gf_w = nn.Parameter(torch.tensor(1.0))
        self.h_int = nn.Linear(hid, 5); self.h_sit = nn.Linear(hid, 6); self.h_obs = nn.Linear(hid, 3)
        self.h_wm = nn.Sequential(nn.Linear(hid + 3, 64))

    def init_state(self, B, device):
        return torch.zeros(B, self.hid, device=device), torch.zeros(B, self.conn.n, device=device)

    def forward(self, cam, cam_prev, tof, tof_prev, goal, pact, h, r):
        tofn, tofpn = tof / 4.0, tof_prev / 4.0
        feat = looming_features(cam, cam_prev, tof, tof_prev, self.use_cam, self.use_tof)
        esc, dn, r = self.conn(feat, r)
        parts = []
        if self.use_cam:
            parts.append(self.cam_enc(torch.stack([cam, cam - cam_prev], 1)))
        if self.use_tof:
            parts.append(self.tof_enc(torch.cat([tofn.flatten(1), (tofn - tofpn).flatten(1)], 1)))
        x = self.fuse(torch.cat(parts + [goal, pact, dn], 1))
        h = self.gru(x, h)
        goal_cmd = torch.tanh(self.h_act(h))
        gf = dn[:, self.conn.gf_idx].mean(1, keepdim=True)
        gate = torch.sigmoid(self.h_gate(h) + self.gf_w * gf)
        if getattr(self, "disable_escape", False):   # ablation: connectome escape path switched off
            gate = torch.zeros_like(gate)
        act = gate * esc + (1 - gate) * goal_cmd
        out = dict(act=act, gate=gate[:, 0], intent=self.h_int(h), situ=self.h_sit(h), obst=self.h_obs(h),
                   esc=esc, goal_cmd=goal_cmd, dn=dn)
        out["wm"] = self.h_wm(torch.cat([h, act], 1))
        return out, h, r


def n_params(m, trainable_only=True):
    return sum(p.numel() for p in m.parameters() if (p.requires_grad or not trainable_only))


# ----------------------------------------------------------------------------------- data
def rollout(model, n_env, seed, beta, device, noise=0.0, record=True, max_steps=MAX_STEPS, trace=False):
    """Run n_env episodes in lock-step. beta = prob. of executing the expert action (DAgger mix)."""
    sim = Sim(n_env, seed)
    o = sim.observe()
    rng = np.random.default_rng(seed + 7)
    cam_prev, tof_prev = o["cam"].copy(), o["tof"].copy()
    pact = np.zeros((n_env, 3), np.float32)
    if model is not None:
        model.eval(); h, r = model.init_state(n_env, device)
    buf = {k: [] for k in ["cam", "tof", "goal", "pact", "act", "esc", "situ", "intent", "obst", "valid"]}
    tr = []
    for t in range(max_steps):
        a_exp, esc = sim.expert()
        situ, intent, obst = sim.labels(a_exp, esc)
        valid = ~sim.done
        if record:
            for k, v in [("cam", (o["cam"] * 255).astype(np.uint8)), ("tof", o["tof"].astype(np.float16)), ("goal", o["goal"]),
                         ("pact", pact), ("act", a_exp / ACT_SCALE), ("esc", esc), ("situ", situ), ("intent", intent),
                         ("obst", obst), ("valid", valid)]:
                buf[k].append(v)
        a_exec = a_exp + noise * rng.standard_normal(a_exp.shape).astype(np.float32) * ACT_SCALE * 0.3
        if model is not None:
            with torch.no_grad():
                T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float().to(device)
                out, h, r = model(T(o["cam"]), T(cam_prev), T(o["tof"]), T(tof_prev), T(o["goal"]), T(pact), h, r)
            a_mod = out["act"].cpu().numpy() * ACT_SCALE
            use_exp = rng.random(n_env) < beta
            a_exec = np.where(use_exp[:, None], a_exec, a_mod)
            if trace and t % 5 == 0 and valid[0]:
                tr.append(explain(out, 0, t))
        cam_prev, tof_prev = o["cam"], o["tof"]
        pact = (a_exec / ACT_SCALE).astype(np.float32)
        o = sim.step(a_exec)
        if sim.done.all():
            break
    res = dict(success=float((sim.outcome == 1).mean()), collision=float((sim.outcome == 2).mean()),
               timeout=float((sim.outcome == 3).mean() + (sim.outcome == 0).mean()))
    data = {k: np.stack(v) for k, v in buf.items()} if record else None
    return data, res, tr


def explain(out, i, t):
    """Decode the heads into a human-readable 'what is happening / what I'm doing' line."""
    s = torch.sigmoid(out["situ"][i]).cpu().numpy()
    it = int(out["intent"][i].argmax()); ob = out["obst"][i].cpu().numpy()
    seen = [SITU[k] for k in range(6) if s[k] > 0.5]
    ang = math.degrees(math.atan2(ob[1], ob[0])); dist = ob[2] * 4
    side = "left" if ang > 15 else "right" if ang < -15 else "ahead"
    dn = out["dn"][i].cpu().numpy()
    a = out["act"][i].cpu().numpy() * ACT_SCALE
    return (f"t={t * DT:5.1f}s | sees: {', '.join(seen) or 'clear'} | nearest obstacle {dist:.1f} m {side} ({ang:+.0f} deg) | "
            f"escape-gate {float(out['gate'][i]):.2f} (GF/DN peak {dn.max():.2f}) | intent: {INTENTS[it]} | "
            f"cmd vx={a[0]:+.2f} vy={a[1]:+.2f} yaw={a[2]:+.2f}")


class Dataset:
    def __init__(self):
        self.chunks = []

    def add(self, d):
        self.chunks.append(d)

    def batches(self, seq, bs, rng, device, n_batches):
        T_tot = [(c["valid"].shape[0], c["valid"].shape[1]) for c in self.chunks]
        for _ in range(n_batches):
            ci = rng.integers(0, len(self.chunks), bs)
            out = {k: [] for k in ["cam", "camp", "tof", "tofp", "goal", "pact", "act", "esc", "situ", "intent", "obst", "valid", "tof_next"]}
            for c in ci:
                C = self.chunks[c]; T, N = T_tot[c]
                if T < seq + 2: continue
                t0 = rng.integers(1, T - seq - 1); e = rng.integers(0, N)
                sl = slice(t0, t0 + seq); slp = slice(t0 - 1, t0 + seq - 1); sln = slice(t0 + 1, t0 + seq + 1)
                out["cam"].append(C["cam"][sl, e]); out["camp"].append(C["cam"][slp, e])
                out["tof"].append(C["tof"][sl, e]); out["tofp"].append(C["tof"][slp, e]); out["tof_next"].append(C["tof"][sln, e])
                for k in ["goal", "pact", "act", "esc", "situ", "intent", "obst"]:
                    out[k].append(C[k][sl, e])
                out["valid"].append(C["valid"][sl, e] & C["valid"][sln, e])
            b = {}
            for k, v in out.items():
                x = torch.from_numpy(np.stack(v, 1))  # (seq, B, ...)
                if k in ("cam", "camp"): x = x.float() / 255
                elif k == "intent": x = x.long()
                elif k in ("valid", "esc"): x = x.float()
                else: x = x.float()
                b[k] = x.to(device, non_blocking=True)
            yield b


def train_epochs(model, ds, device, steps, lr=2e-3, seq=24, burn=6, bs=128, seed=0):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = np.random.default_rng(seed)
    model.train(); logs = []
    for it, b in enumerate(ds.batches(seq, bs, rng, device, steps)):
        B = b["cam"].shape[1]
        h, r = model.init_state(B, device)
        tot = {}
        loss = 0
        for t in range(seq):
            out, h, r = model(b["cam"][t], b["camp"][t], b["tof"][t], b["tofp"][t], b["goal"][t], b["pact"][t], h, r)
            if t < burn: continue
            m = b["valid"][t]; den = m.sum() + 1
            # threat moments are rare (~2% of steps): upweight them, and train the connectome
            # escape readout directly on the expert's dodge (a supervised "reflex")
            wt = m * (1 + 9 * b["esc"][t]); den_w = wt.sum() + 1
            la = (((out["act"] - b["act"][t]) ** 2).sum(1) * wt).sum() / den_w
            le = (((out["esc"] - b["act"][t]) ** 2).sum(1) * m * b["esc"][t]).sum() / (m * b["esc"][t]).sum().clamp(min=1)
            li = (F.cross_entropy(out["intent"], b["intent"][t], reduction="none") * m).sum() / den
            ls = (F.binary_cross_entropy_with_logits(out["situ"], b["situ"][t], reduction="none").sum(1) * m).sum() / den
            lo = (((out["obst"] - b["obst"][t]) ** 2).sum(1) * m).sum() / den
            lw = (((out["wm"] - b["tof_next"][t].flatten(1) / 4.0) ** 2).mean(1) * m).sum() / den
            lg = (F.binary_cross_entropy(out["gate"].clamp(1e-4, 1 - 1e-4), b["esc"][t], reduction="none") * wt).sum() / den_w
            l = 4 * la + 0.5 * li + 0.3 * ls + 0.5 * lo + 2 * lw + 1.0 * lg + 1.0 * le
            loss = loss + l
            for k_, v_ in [("act", la), ("intent", li), ("situ", ls), ("obst", lo), ("wm", lw), ("gate", lg), ("esc", le)]:
                tot[k_] = tot.get(k_, 0) + float(v_.detach()) / (seq - burn)
        opt.zero_grad(); (loss / (seq - burn)).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if it % 50 == 0: logs.append(tot)
    return logs[-1] if logs else {}


# ----------------------------------------------------------------------------------- experiment driver
def load_connectome(path=None):
    if path and os.path.exists(path):
        return dict(np.load(path, allow_pickle=False))
    return dict(np.load(io.BytesIO(base64.b64decode(CONNECTOME_B64)), allow_pickle=False))


KAGGLE_ARGS = None  # make_kaggle.py bakes CLI args here (script kernels take no arguments)
CONNECTOME_B64 = ""  # filled in by make_kaggle.py for the self-contained Kaggle script


def run_variant(name, cdata, device, cfg, ds_seed_base, log, expert_ds=None, deadline=None):
    width, use_cam, use_tof = cfg["width"], cfg.get("cam", True), cfg.get("tof", True)
    torch.manual_seed(0)
    model = HybridNet(cdata, width, use_cam, use_tof, cfg.get("shuffle", False)).to(device)
    info = dict(name=name, width=width, cam=use_cam, tof=use_tof, params=n_params(model))
    log(f"[{name}] params={info['params']:,}")
    ds = Dataset()
    if expert_ds is not None:
        for c in expert_ds.chunks: ds.add(c)
    t0 = time.time()
    for rnd, beta in enumerate(cfg["betas"]):
        if deadline and time.time() > deadline: log(f"[{name}] deadline hit, stopping DAgger at round {rnd}"); break
        if not (rnd == 0 and expert_ds is not None):
            d, res, _ = rollout(model if beta < 1 else None, cfg["n_env"], ds_seed_base + 1000 * rnd, beta, device, noise=0.5 if beta == 1 else 0.0)
            ds.add(d); log(f"[{name}] round {rnd} beta={beta} collected {int(d['valid'].sum()):,} steps (driver success {res['success']:.2f})")
        lg = train_epochs(model, ds, device, cfg["steps"], seed=rnd)
        log(f"[{name}] round {rnd} train " + " ".join(f"{k}={v:.3f}" for k, v in lg.items()))
    _, res, tr = rollout(model, cfg["n_eval"], 99991, 0.0, device, record=False, trace=True)
    info.update(res); info["train_s"] = time.time() - t0; info["trace"] = tr[:40]
    log(f"[{name}] EVAL success={res['success']:.2f} collision={res['collision']:.2f} timeout={res['timeout']:.2f}")
    return model, info, ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="out")
    ap.add_argument("--budget_min", type=float, default=40)
    ap.add_argument("--connectome", default="connectome_looming.npz")
    ap.add_argument("--variants", default="", help="comma list to restrict, e.g. w0.25_both,w0.25_tof_only")
    ap.add_argument("--steps", type=int, default=0); ap.add_argument("--n_env", type=int, default=0)
    a = ap.parse_args(KAGGLE_ARGS)
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time(); deadline = t_start + a.budget_min * 60
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(s):
        s = f"[{time.time() - t_start:6.0f}s] {s}"; print(s, flush=True); logf.write(s + "\n"); logf.flush()

    cdata = load_connectome(a.connectome)
    log(f"device={device} connectome neurons={len(cdata['type'])} edges={len(cdata['w'])}")
    # expert data on the expert-driven policy is shared between all variants
    sim_t = time.time(); _, r_exp, _ = rollout(None, 64 if not a.smoke else 8, 99991, 1.0, device, record=False, max_steps=MAX_STEPS if not a.smoke else 60)
    log(f"expert eval: {r_exp}  ({time.time() - sim_t:.1f}s)")

    if a.smoke:
        base = dict(n_env=8, n_eval=8, steps=4, betas=[1.0, 0.5])
        variants = [("w0.25_both", dict(base, width=0.25))]
    else:
        base = dict(n_env=192, n_eval=128, steps=500, betas=[1.0, 0.7, 0.4, 0.1])
        variants = [("w1.0_both", dict(base, width=1.0)), ("w0.5_both", dict(base, width=0.5)),
                    ("w0.25_both", dict(base, width=0.25)), ("w0.125_both", dict(base, width=0.125)),
                    ("w0.25_tof_only", dict(base, width=0.25, cam=False)), ("w0.25_cam_only", dict(base, width=0.25, tof=False)),
                    ("w0.25_shuffled", dict(base, width=0.25, shuffle=True))]
    if a.variants:
        keep = a.variants.split(","); variants = [v for v in variants if v[0] in keep]
    for _, c in variants:
        if a.steps: c["steps"] = a.steps
        if a.n_env: c["n_env"] = a.n_env
    if a.steps: base["steps"] = a.steps
    if a.n_env: base["n_env"] = a.n_env
    expert_ds = Dataset()
    d, res, _ = rollout(None, base["n_env"], 12345, 1.0, device, noise=0.5, max_steps=MAX_STEPS if not a.smoke else 40)
    expert_ds.add(d); log(f"expert dataset {int(d['valid'].sum()):,} steps")
    results = {"expert": r_exp, "variants": []}
    for i, (name, cfg) in enumerate(variants):
        if time.time() > deadline: log(f"budget exhausted before {name}"); break
        remaining = len(variants) - i
        vdeadline = time.time() + (deadline - time.time()) / remaining * 0.9
        model, info, _ = run_variant(name, cdata, device, cfg, 2000 + 10000 * i, log, expert_ds, vdeadline)
        torch.save(model.state_dict(), os.path.join(a.out, f"{name}.pt"))
        results["variants"].append(info)
        json.dump(results, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
