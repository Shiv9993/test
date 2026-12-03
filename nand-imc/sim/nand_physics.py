"""
Behavioural + electrical model of a planar SLC NAND flash array.

Purpose: decide what is physically measurable BEFORE buying or desoldering
anything. The model is deliberately simple, but every mechanism in it is a
real NAND mechanism:

  * Cell threshold voltages (Vth) with an erased distribution and a
    per-cell programming "speed" (ISPP intercept).
  * ISPP programming (incremental step pulse + verify), which the chip runs
    internally after the 0x10 confirm. Aborting it with RESET (0xFF) part way
    through leaves cells at intermediate Vth: "partial programming".
  * Word-line-to-word-line capacitive coupling (programming WL n shifts the
    Vth of cells on WL n+-1 a little).
  * NAND string electrical model: the selected cell is a MOSFET (EKV model,
    valid from sub-threshold to strong inversion) in series with the
    resistances of the other 63 cells (driven at Vpass) and the select
    gates. Cells BELOW the selected one (source side) raise its source
    voltage, cells ABOVE (drain side) eat into its Vds.
  * Bitline sensing: a 1-bit comparator. The bitline reads "1" (erased /
    conducting) when the string current exceeds a trip current I_trip.
  * Optional vendor test-mode operations (multi-block sensing with an
    adjustable trip current) that are NOT available through public
    commands. They are kept separate and clearly named so the simulation
    never quietly assumes them.

All numbers are order-of-magnitude values for a ~50-90 nm planar SLC part
(K9F1G08 / W29N01 / MT29F1G08 class). They are NOT calibrated against a
specific chip; the experiments in host/experiments exist to calibrate them.

Conventions:
  bit 1 = erased   = cell conducts at the read voltage
  bit 0 = programmed = cell blocks current at the read voltage
  "row" = block * pages_per_block + page   (SLC: one page per word line)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class NandParams:
    # geometry
    pages_per_block: int = 64          # = word lines per string for SLC
    page_bytes: int = 2112             # 2048 data + 64 spare
    n_blocks: int = 1024
    # erased state
    vth_erase_mean: float = -2.5       # V
    vth_erase_sd: float = 0.35
    # ISPP programming (internal to the chip)
    v_verify: float = 1.0              # program-verify level
    ispp_step: float = 0.35            # Vpgm increment per loop -> ~dVth per loop
    t_setup_us: float = 8.0            # charge-pump ramp before first pulse
    t_loop_us: float = 20.0            # one pulse + one verify
    t_pulse_us: float = 12.0           # pulse part of the loop
    max_loops: int = 25
    v_start_mean: float = -3.0         # Vth the cell would reach after loop 0
    v_start_sd: float = 0.5            # cell-to-cell programming speed spread
    coupling_wl: float = 0.06          # fraction of neighbour dVth coupled in
    # read biasing
    v_read: float = 0.0                # selected WL read voltage (nominal)
    v_pass: float = 5.0                # unselected WL pass voltage
    v_bl: float = 0.5                  # bitline clamp voltage
    read_noise_sd: float = 0.015       # V, random telegraph + thermal per read
    # string electrical
    r_fixed: float = 50e3              # select gates + bitline + contacts (ohm)
    r_fixed_sd_frac: float = 0.10      # string-to-string spread of r_fixed
    r_bl_shared: float = 5e3           # bitline + clamp resistance shared by
                                       # all strings sensed on one bitline
    sa_offset_sd_frac: float = 0.05    # per-bitline sense-amp trip offset
    kp_pass: float = 53e-6             # A/V^2, pass-cell triode coefficient
    i_spec: float = 0.6e-6             # EKV specific current of selected cell
    n_slope: float = 1.5               # sub-threshold slope factor
    v_t: float = 0.0259                # kT/q at 300 K
    i_trip: float = 200e-9             # sense-amp trip current (A)
    # timing (for latency estimates)
    t_read_us: float = 25.0
    t_erase_us: float = 2000.0

    @property
    def cells_per_page(self) -> int:
        return self.page_bytes * 8


# --------------------------------------------------------------------------
# Device equations
# --------------------------------------------------------------------------
def _ekv_f(x):
    """EKV interpolation function F(x) = ln^2(1 + exp(x/2))."""
    return np.logaddexp(0.0, x / 2.0) ** 2


def pass_cell_resistance(vth, p: NandParams):
    """Triode resistance of an unselected cell driven at Vpass."""
    vov = np.maximum(p.v_pass - vth, 0.05)
    return 1.0 / (p.kp_pass * vov)


def string_current(vg_minus_vth, r_below, r_above, p: NandParams, iters: int = 48):
    """
    Self-consistent current of a NAND string (vectorised over strings).

    The selected cell (EKV) sits between r_below (to source line) and
    r_above (to the bitline at v_bl). Solve I = I_cell(Vs = I r_below,
    Vd = v_bl - I r_above) by bisection. I_cell decreases monotonically in I,
    so the root is unique.
    """
    vg_minus_vth = np.asarray(vg_minus_vth, dtype=float)
    r_below = np.broadcast_to(r_below, vg_minus_vth.shape)
    r_above = np.broadcast_to(r_above, vg_minus_vth.shape)
    vp = vg_minus_vth / p.n_slope
    lo = np.zeros_like(vp)
    hi = p.v_bl / (r_below + r_above)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        vs = mid * r_below
        vd = p.v_bl - mid * r_above
        icell = p.i_spec * (_ekv_f((vp - vs) / p.v_t) - _ekv_f((vp - vd) / p.v_t))
        too_low = mid < icell          # g(I) = I - Icell(I) < 0 -> root above
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------
# Array model
# --------------------------------------------------------------------------
@dataclass
class Block:
    vth: np.ndarray        # (pages, cells) current threshold voltages
    v_start: np.ndarray    # (pages, cells) per-cell ISPP intercept (fixed)
    r_fixed: np.ndarray    # (cells,) per-string fixed resistance (fixed)
    erase_count: int = 0


class NandArray:
    """A lazily-allocated array of blocks with public + test-mode operations."""

    def __init__(self, params: NandParams | None = None, seed: int = 0):
        self.p = params or NandParams()
        self.rng = np.random.default_rng(seed)
        self.blocks: dict[int, Block] = {}
        self.vref_offset = 0.0           # read-retry style offset (V)
        # fixed per-bitline sense-amplifier mismatch
        self.sa_gain = 1.0 + self.p.sa_offset_sd_frac * self.rng.standard_normal(
            self.p.cells_per_page)

    # ---- helpers ---------------------------------------------------------
    def _block(self, b: int) -> Block:
        if not 0 <= b < self.p.n_blocks:
            raise ValueError(f"block {b} out of range")
        if b not in self.blocks:
            p, r = self.p, self.rng
            shape = (p.pages_per_block, p.cells_per_page)
            # Factory state: erased.
            self.blocks[b] = Block(
                vth=r.normal(p.vth_erase_mean, p.vth_erase_sd, shape),
                v_start=r.normal(p.v_start_mean, p.v_start_sd, shape),
                r_fixed=p.r_fixed * (1 + p.r_fixed_sd_frac * r.standard_normal(p.cells_per_page)),
            )
        return self.blocks[b]

    def split_row(self, row: int):
        return divmod(row, self.p.pages_per_block)

    # ---- public command set ---------------------------------------------
    def erase(self, block: int) -> float:
        blk = self._block(block)
        blk.vth = self.rng.normal(self.p.vth_erase_mean, self.p.vth_erase_sd, blk.vth.shape)
        blk.erase_count += 1
        return self.p.t_erase_us

    def program(self, row: int, bits: np.ndarray, abort_us: float | None = None):
        """
        Page program (0x80 ... 0x10). bits: array of 0/1 per cell; 0 = program.
        abort_us: issue RESET this many microseconds after the 0x10 confirm.
        Returns (busy_us, passed). busy_us is the internal tPROG when not
        aborted (this is itself an analog observable: slow cells -> more loops).
        """
        p = self.p
        b, pg = self.split_row(row)
        blk = self._block(b)
        bits = np.asarray(bits).astype(bool)
        to_prog = ~bits
        vth = blk.vth[pg].copy()
        before = vth.copy()
        vstart = blk.v_start[pg]
        inhibited = ~to_prog | (vth >= p.v_verify)   # pre-verify
        t_budget = np.inf if abort_us is None else float(abort_us)
        t = p.t_setup_us                 # start time of loop k's pulse
        passed = False
        for k in range(p.max_loops):
            if inhibited.all():
                passed = True
                break
            if t >= t_budget:            # RESET arrived before this pulse
                break
            # Pulse k; may be cut short by RESET. Vth after a full pulse k is
            # v_start + k*step (ISPP steady state: dVth/loop = dVpgm/loop).
            frac = min(1.0, (t_budget - t) / p.t_pulse_us)
            target = vstart + (k - 1 + frac) * p.ispp_step
            active = ~inhibited
            vth[active] = np.maximum(vth[active], target[active])
            if frac < 1.0:
                break
            if t + p.t_loop_us > t_budget:   # RESET during verify
                break
            inhibited |= vth >= p.v_verify
            t += p.t_loop_us
        else:
            passed = bool(inhibited.all())
        blk.vth[pg] = vth
        dv = vth - before
        for nb in (pg - 1, pg + 1):
            if 0 <= nb < p.pages_per_block:
                blk.vth[nb] += p.coupling_wl * dv
        busy = t if abort_us is None else abort_us
        return busy, passed

    def string_currents(self, row: int, vref: float | None = None, noise: bool = True):
        """Current of every string in the block when WL `page` is selected."""
        p = self.p
        b, pg = self.split_row(row)
        blk = self._block(b)
        r_cells = pass_cell_resistance(blk.vth, p)
        r_below = 0.5 * blk.r_fixed + r_cells[:pg].sum(axis=0)
        r_above = 0.5 * blk.r_fixed + r_cells[pg + 1:].sum(axis=0)
        vth_sel = blk.vth[pg]
        if noise:
            vth_sel = vth_sel + self.rng.normal(0, p.read_noise_sd, vth_sel.shape)
        vg = (p.v_read if vref is None else vref) + self.vref_offset
        return string_current(vg - vth_sel, r_below, r_above, p)

    def read(self, row: int, vref: float | None = None) -> np.ndarray:
        """Page read (0x00 ... 0x30). Returns 0/1 per cell."""
        return (self.string_currents(row, vref) > self.p.i_trip * self.sa_gain).astype(np.uint8)

    # ---- vendor TEST-MODE operations (not available via public commands) --
    def testmode_multi_block_currents(self, rows, vref: float | None = None):
        """Sum of string currents when several blocks are selected at once
        (Flash-Cosmos-style multi-block sensing). Rows must be in distinct
        blocks: each block contributes one string per bitline in parallel."""
        blocks = [self.split_row(r)[0] for r in rows]
        if len(set(blocks)) != len(blocks):
            raise ValueError("multi-block sensing needs distinct blocks")
        total = 0.0
        for r in rows:
            total = total + self.string_currents(r, vref)
        # The shared bitline/clamp resistance drops part of v_bl when many
        # strings conduct at once -> compressive (saturating) summation.
        return total / (1.0 + total * self.p.r_bl_shared / self.p.v_bl)

    def testmode_multi_block_read(self, rows, i_trip: float | None = None, vref=None):
        """1-bit read of the summed bitline current with an adjustable
        trip current (sense-time / precharge trim in a test mode)."""
        it = self.p.i_trip if i_trip is None else i_trip
        cur = self.testmode_multi_block_currents(rows, vref)
        return (cur > it * self.sa_gain).astype(np.uint8)


def bytes_to_bits(data: bytes, n_cells: int | None = None) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8), bitorder="little")
    return bits if n_cells is None else bits[:n_cells]


def bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="little").tobytes()
