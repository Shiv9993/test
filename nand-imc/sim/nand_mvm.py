"""
Mapping a binary (+-1) weight matrix onto NAND blocks / word lines / bitlines,
and running matrix-vector products on the simulated array.

Two execution modes
-------------------
exact   (public commands only, works on any chip TODAY)
        One ordinary page read per input. The controller counts matches
        (XNOR + popcount). The NAND stores the weights and the sense amps do
        the 1-bit comparison of each cell, but the SUM happens in the
        controller. Bit-exact, verifiable, but not analog summation.

analog  (requires a vendor TEST MODE: multi-block sensing + trimmable
        sense threshold, as in Flash-Cosmos)
        M input-slots are sensed at once; their string currents add on each
        bitline (Kirchhoff). The 1-bit sense amp is swept over L trip
        currents to get a thermometer code of the count. The SUM happens in
        the array physics.

Layout (XNOR / complement scheme)
---------------------------------
Each input slot s (0..M-1) owns a PAIR of blocks (A_s, B_s).
Input i lives in group g = i // M, slot s = i % M, and on word line (page)
g + page_base of both blocks of pair s.
Column (bitline) j = output neuron j.

  cell(A_s, WL g, col j) = erased (conducts) iff W[i, j] == +1
  cell(B_s, WL g, col j) = erased (conducts) iff W[i, j] == -1

At run time select A_s if x_i == +1 else B_s. The string conducts iff
x_i == W[i, j], so the number of conducting strings on bitline j is
popcount(XNOR(x, W[:, j])) and dot = 2*popcount - n_in.

Because every word line in a string is a separate storage row, the same 2M
blocks hold up to pages_per_block groups -> n_in up to M * pages_per_block
before more blocks are needed. Only ONE word line per string may be the
"selected" one in a read (series string), so groups are read one after the
other and their partial counts are accumulated by the controller.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from nand_physics import NandArray, NandParams


# --------------------------------------------------------------------------
# Cost / layout planner (no simulation, just bookkeeping)
# --------------------------------------------------------------------------
@dataclass
class LayerPlan:
    n_in: int
    n_out: int
    slots: int            # M: blocks sensed simultaneously (pairs -> 2M blocks)
    levels: int           # trip levels per group read (analog mode)
    groups: int
    tiles: int            # column tiles (n_out > cells per page)
    blocks_used: int
    pages_used_per_block: int
    reads_exact: int
    reads_analog: int
    reads_sign: int       # binary neuron, n_in <= M: 1 read/group at threshold
    t_exact_ms: float
    t_analog_ms: float
    t_sign_ms: float
    bitline_utilisation: float


def plan_layer(n_in: int, n_out: int, p: NandParams, slots: int = 8,
               levels: int | None = None, bus_mbyte_s: float = 10.0,
               cmd_overhead_us: float = 5.0) -> LayerPlan:
    """Count reads and estimate latency for one binary layer.

    Each read costs tR + command overhead + transfer of only the needed
    columns (random data output 05h/E0h lets us skip unused bytes).
    """
    levels = levels if levels is not None else slots     # full thermometer
    cpp = p.cells_per_page
    tiles = math.ceil(n_out / cpp)
    cols_per_tile = min(n_out, cpp)
    groups = math.ceil(n_in / slots)
    rows_needed = groups * tiles
    pages_per_block = min(rows_needed, p.pages_per_block)
    block_sets = math.ceil(rows_needed / p.pages_per_block)
    blocks_used = 2 * slots * block_sets
    t_xfer = (cols_per_tile / 8) / (bus_mbyte_s * 1e6) * 1e6       # us
    t_one = p.t_read_us + cmd_overhead_us + t_xfer
    reads_exact = n_in * tiles
    reads_analog = groups * tiles * levels
    # Lower bound for 'sign only' layers: one threshold read per group.
    # Exact only when groups == 1 (otherwise partial sums are needed);
    # used here as the best case the architecture can reach.
    reads_sign = groups * tiles
    return LayerPlan(
        n_in, n_out, slots, levels, groups, tiles, blocks_used,
        pages_per_block, reads_exact, reads_analog, reads_sign,
        reads_exact * t_one / 1e3, reads_analog * t_one / 1e3,
        reads_sign * t_one / 1e3, n_out / (tiles * cpp),
    )


# --------------------------------------------------------------------------
# Programmed layer on the simulated array
# --------------------------------------------------------------------------
class NandBinaryLayer:
    def __init__(self, array: NandArray, W: np.ndarray, slots: int = 8,
                 block_base: int = 0, page_base: int = 0):
        W = np.asarray(W)
        assert set(np.unique(W)) <= {-1, 1}, "weights must be +-1"
        self.a, self.W, self.M = array, W, slots
        self.n_in, self.n_out = W.shape
        p = array.p
        if self.n_out > p.cells_per_page:
            raise ValueError("demo mapper handles one column tile")
        self.groups = math.ceil(self.n_in / slots)
        if page_base + self.groups > p.pages_per_block:
            raise ValueError("not enough word lines; use more block sets")
        self.block_base, self.page_base = block_base, page_base
        self._program()

    def block_of(self, slot: int, use_b: bool) -> int:
        return self.block_base + 2 * slot + int(use_b)

    def row(self, block: int, group: int) -> int:
        return block * self.a.p.pages_per_block + self.page_base + group

    def _program(self):
        p = self.a.p
        for s in range(self.M):
            for blk in (self.block_of(s, False), self.block_of(s, True)):
                if self.page_base == 0:
                    self.a.erase(blk)
        for g in range(self.groups):          # program WLs in order 0..63
            for s in range(self.M):
                i = g * self.M + s
                bits_a = np.zeros(p.cells_per_page, np.uint8)   # pad: programmed
                bits_b = np.zeros(p.cells_per_page, np.uint8)
                if i < self.n_in:
                    bits_a[: self.n_out] = self.W[i] == 1
                    bits_b[: self.n_out] = self.W[i] == -1
                # Columns beyond n_out stay programmed (non-conducting).
                self.a.program(self.row(self.block_of(s, False), g), bits_a)
                self.a.program(self.row(self.block_of(s, True), g), bits_b)

    # ---- exact mode: public commands ---------------------------------------
    def matvec_exact(self, x: np.ndarray):
        """Returns (dot, n_reads). One normal page read per input."""
        x = np.asarray(x)
        pop = np.zeros(self.n_out, np.int64)
        for i in range(self.n_in):
            g, s = divmod(i, self.M)
            r = self.row(self.block_of(s, x[i] == -1), g)
            pop += self.a.read(r)[: self.n_out]
        return 2 * pop - self.n_in, self.n_in

    # ---- analog mode: TEST MODE multi-block sensing -------------------------
    def _group_rows(self, x, g):
        rows = []
        for s in range(self.M):
            i = g * self.M + s
            use_b = (x[i] == -1) if i < self.n_in else False
            rows.append(self.row(self.block_of(s, use_b), g))
        return rows

    def calibrate_levels(self, n_patterns: int = 6, seed: int = 123) -> np.ndarray:
        """Find the M trip currents that separate count k-1 from k.

        On hardware this is done by applying known inputs (the weights are
        known, so every column's true count is known) and sweeping the
        sense-trim to find where columns of each count flip. Here the
        simulator's currents (scaled by each bitline's sense-amp gain, i.e.
        what a trim sweep would observe) stand in for that sweep.
        Returns trips[k-1] = boundary between k-1 and k, k = 1..M.
        """
        rng = np.random.default_rng(seed)
        per_k = {k: [] for k in range(self.M + 1)}
        gain = self.a.sa_gain[: self.n_out]
        for _ in range(n_patterns):
            x = rng.choice([-1, 1], self.n_in)
            for g in range(self.groups):
                lo, hi = g * self.M, min((g + 1) * self.M, self.n_in)
                true = ((x[lo:hi, None] == self.W[lo:hi]).sum(0))
                cur = self.a.testmode_multi_block_currents(self._group_rows(x, g))
                eff = cur[: self.n_out] / gain
                for k in range(self.M + 1):
                    per_k[k].extend(eff[true == k])
        med = np.array([np.median(per_k[k]) if per_k[k] else np.nan
                        for k in range(self.M + 1)])
        # fill gaps (counts never observed) by linear interpolation
        idx = np.arange(self.M + 1)
        ok = ~np.isnan(med)
        med = np.interp(idx, idx[ok], med[ok])
        return 0.5 * (med[:-1] + med[1:])

    def matvec_analog(self, x: np.ndarray, trips: np.ndarray):
        """Returns (dot_estimate, n_reads).

        Per group: M one-bit reads, each at one trip current (thermometer).
        Each read is a fresh physical read (new noise)."""
        x = np.asarray(x)
        pop = np.zeros(self.n_out)
        reads = 0
        for g in range(self.groups):
            rows = self._group_rows(x, g)
            code = np.zeros(self.n_out)
            for k, t in enumerate(trips, start=1):
                bits = self.a.testmode_multi_block_read(rows, i_trip=t)[: self.n_out]
                code = np.where(bits == 1, k, code)
                reads += 1
            pop += code
        return 2 * pop - self.n_in, reads
