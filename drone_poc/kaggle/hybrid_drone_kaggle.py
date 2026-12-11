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


KAGGLE_ARGS = ['--variants', 'w0.25_shuffled,w0.25_both', '--n_env', '96', '--steps', '250', '--budget_min', '30'] or None  # make_kaggle.py bakes CLI args here (script kernels take no arguments)
CONNECTOME_B64 = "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"  # filled in by make_kaggle.py for the self-contained Kaggle script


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
    ap.add_argument("--out", default="/kaggle/working/out")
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
