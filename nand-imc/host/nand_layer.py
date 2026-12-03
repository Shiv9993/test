"""
Binary (+-1) layer stored in a real or simulated NAND through the backend
API (nandio). Same layout as sim/nand_mvm.py (XNOR complement scheme):

  input slot s -> block pair (A_s, B_s); input i -> group g = i // M on WL g
  A cell erased (conducts) iff W[i, j] = +1 ; B cell is the complement
  select A_s if x_i = +1 else B_s  ->  bit = XNOR(x_i, W[i, j])

matvec_exact() uses only public commands: one page read per input, and only
the bytes holding the n_out columns are transferred.
"""
from __future__ import annotations

import math

import numpy as np


class BackendBinaryLayer:
    def __init__(self, nand, W, slots: int = 8, blocks=None, page_base: int = 0,
                 erase: bool = True):
        W = np.asarray(W)
        assert set(np.unique(W)) <= {-1, 1}
        self.nand, self.W, self.M = nand, W, slots
        self.n_in, self.n_out = W.shape
        g = nand.geo
        if self.n_out > g.data_bytes * 8:
            raise ValueError("n_out exceeds one page; tile the columns")
        self.groups = math.ceil(self.n_in / slots)
        if page_base + self.groups > g.pages_per_block:
            raise ValueError("not enough word lines in a block")
        self.blocks = list(blocks) if blocks is not None else list(range(2 * slots))
        assert len(self.blocks) == 2 * slots
        self.page_base = page_base
        self.nbytes = math.ceil(self.n_out / 8)
        self._program(erase)

    def block_of(self, slot, use_b):
        return self.blocks[2 * slot + int(use_b)]

    def row(self, block, group):
        return self.nand.row(block, self.page_base + group)

    def _program(self, erase):
        g = self.nand.geo
        if erase:
            for b in self.blocks:
                self.nand.erase(b)
        for grp in range(self.groups):          # word lines in ascending order
            for s in range(self.M):
                i = grp * self.M + s
                a_bits = np.ones(g.page_bytes * 8, np.uint8)     # unused columns: erased
                b_bits = np.ones(g.page_bytes * 8, np.uint8)
                if i < self.n_in:
                    a_bits[: self.n_out] = self.W[i] == 1
                    b_bits[: self.n_out] = self.W[i] == -1
                else:                                            # padding slot
                    a_bits[: self.n_out] = 0
                    b_bits[: self.n_out] = 0
                for use_b, bits in ((False, a_bits), (True, b_bits)):
                    _, ok = self.nand.program_bits(self.row(self.block_of(s, use_b), grp), bits)
                    if ok is False:
                        raise RuntimeError("program status FAIL - block worn or bad")

    def verify(self) -> int:
        """Read back every stored row; return the number of wrong weight bits."""
        bad = 0
        for i in range(self.n_in):
            grp, s = divmod(i, self.M)
            for use_b, want in ((False, self.W[i] == 1), (True, self.W[i] == -1)):
                got = self._bits(self.row(self.block_of(s, use_b), grp))
                bad += int((got != want).sum())
        return bad

    def _bits(self, row):
        raw = self.nand.read(row, col=0, n=self.nbytes)
        return np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little")[: self.n_out]

    def matvec_exact(self, x):
        pop = np.zeros(self.n_out, np.int64)
        for i in range(self.n_in):
            grp, s = divmod(i, self.M)
            pop += self._bits(self.row(self.block_of(s, x[i] == -1), grp))
        return 2 * pop - self.n_in
