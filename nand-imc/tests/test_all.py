"""Run:  cd nand-imc && python -m pytest -q tests"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "host"))

from nand_physics import NandArray, NandParams  # noqa: E402
from nand_mvm import NandBinaryLayer, plan_layer  # noqa: E402
import nandio  # noqa: E402


# ---------------------------------------------------------------- physics
def test_program_erase_read():
    p = NandParams(page_bytes=32)
    a = NandArray(p, seed=0)
    a.erase(0)
    assert a.read(3).all()
    bits = np.random.default_rng(0).integers(0, 2, p.cells_per_page)
    busy, ok = a.program(3, bits)
    assert ok and 100 < busy < 700
    assert (a.read(3) == bits).all()


def test_partial_program_is_monotonic_in_abort_time():
    p = NandParams(page_bytes=32)
    a = NandArray(p, seed=1)
    z = np.zeros(p.cells_per_page, np.uint8)
    means = []
    for t in (0, 100, 150, 200, 250, 400):
        a.erase(0)
        a.program(5, z, abort_us=t)
        means.append(a.blocks[0].vth[5].mean())
    assert all(np.diff(means) >= 0) and means[-1] > 0.9


def test_multi_block_nominal_read_is_or():
    p = NandParams(page_bytes=16)
    a = NandArray(p, seed=2)
    z = np.zeros(p.cells_per_page, np.uint8)
    for b in range(3):
        a.erase(b)
        a.program(b * p.pages_per_block + 1, z)
    ppb = p.pages_per_block
    assert a.testmode_multi_block_read([1, ppb + 1, 2 * ppb + 1]).sum() == 0
    assert a.testmode_multi_block_read([0, ppb + 1, 2 * ppb + 1]).all()


def test_exact_mode_is_bit_exact():
    rng = np.random.default_rng(3)
    a = NandArray(NandParams(page_bytes=4), seed=3)
    W = rng.choice([-1, 1], (20, 32))
    lay = NandBinaryLayer(a, W, slots=8)
    for _ in range(5):
        x = rng.choice([-1, 1], 20)
        d, n = lay.matvec_exact(x)
        assert (d == x @ W).all() and n == 20


def test_source_side_neighbours_raise_apparent_vth():
    p = NandParams(page_bytes=16, read_noise_sd=0.0)
    a = NandArray(p, seed=4)
    a.erase(0)
    before = a.string_currents(32, noise=False)
    z = np.zeros(p.cells_per_page, np.uint8)
    for w in range(0, 20):
        a.program(w, z)
    after = a.string_currents(32, noise=False)
    assert (after < before).all()


def test_planner_counts():
    pl = plan_layer(1024, 1024, NandParams(), slots=8)
    assert pl.reads_exact == 1024 and pl.groups == 128 and pl.reads_sign == 128


# --------------------------------------------- host <-> firmware protocol
class FakeFirmware:
    """Line-protocol twin of firmware/pico/main.c on a purely digital chip."""

    def __init__(self, geo):
        self.geo = geo
        self.pages = {}
        self.tx = bytearray()
        self.out = []
        self.inbuf = b""
        self.features = {}
        self.hynix = {}
        self.log = []

    # pyserial-ish surface
    def write(self, b):
        self.inbuf += b
        while b"\n" in self.inbuf:
            ln, self.inbuf = self.inbuf.split(b"\n", 1)
            self._handle(ln.decode())

    def readline(self):
        return (self.out.pop(0) + "\n").encode() if self.out else b""

    def reset_input_buffer(self):
        pass

    def _handle(self, ln):
        cmd, _, args = ln.partition(" ")
        cmd = cmd.upper()
        if cmd == "PING":
            self.out.append("OK nandpico 1 clk=125000000")
        elif cmd in ("WP", "STROBE", "DIE"):
            self.out.append("OK")
        elif cmd == "TXCLR":
            self.tx = bytearray()
            self.out.append("OK tx=0")
        elif cmd == "TX":
            self.tx += bytes.fromhex(args)
            self.out.append(f"OK tx={len(self.tx)}")
        elif cmd == "SEQ":
            self._seq(args.split())

    def _page(self, row):
        return self.pages.setdefault(row, bytearray(b"\xff" * self.geo.page_bytes))

    def _seq(self, toks):
        self.log.append(toks)
        rx, busy, pos = bytearray(), [], 0
        cmd, addr, wr, rd_ptr = None, [], [], 0
        g = self.geo
        nc = g.col_cycles

        def col_row():
            col = sum(b << (8 * i) for i, b in enumerate(addr[:nc]))
            row = sum(b << (8 * i) for i, b in enumerate(addr[nc:nc + g.row_cycles]))
            return col, row

        aborted = False
        for t in toks:
            k, v = t[0], t[1:]
            if k == "C":
                c = int(v, 16)
                if c == 0x30:
                    col, row = col_row()
                    self.buf, rd_ptr = bytes(self._page(row)), col
                elif c == 0xD0 and cmd == 0x60:
                    row = sum(b << (8 * i) for i, b in enumerate(addr[: g.row_cycles]))
                    blk = row // g.pages_per_block
                    for pg in range(g.pages_per_block):
                        self.pages[blk * g.pages_per_block + pg] = bytearray(b"\xff" * g.page_bytes)
                elif c == 0x10 and cmd == 0x80:
                    self.pending = (col_row(), bytes(wr))
                elif c == 0xFF and cmd == 0x80:
                    aborted = True
                elif c == 0x16 and cmd == 0x36:
                    self.hynix.update(dict(zip(addr, wr)))
                elif c == 0xEC:
                    pp = bytearray(256)
                    pp[0:4] = b"ONFI"
                    pp[80:84] = (2048).to_bytes(4, "little")
                    pp[84:86] = (64).to_bytes(2, "little")
                    pp[92:96] = (64).to_bytes(4, "little")
                    pp[96:100] = (1024).to_bytes(4, "little")
                    self.buf, rd_ptr = bytes(pp), 0
                    cmd = c
                    continue
                if c in (0x00, 0x60, 0x80, 0x90, 0xEE, 0xEF, 0x36, 0x70):
                    cmd, addr, wr = c, [], []
                    if c == 0x70:
                        self.buf, rd_ptr = b"\xe0", 0
            elif k == "A":
                addr.append(int(v, 16))
                if cmd == 0x90:
                    self.buf = {0x00: b"\xef\xf1\x00\x95\x00\x00\x00\x00",
                                0x20: b"ONFI\x00\x00\x00\x00"}.get(addr[0], b"\0" * 8)
                    rd_ptr = 0
                if cmd == 0xEE:
                    self.buf, rd_ptr = self.features.get(addr[0], b"\0" * 4), 0
            elif k == "W":
                wr.append(int(v, 16))
                if cmd == 0xEF and len(wr) == 4:
                    self.features[addr[0]] = bytes(wr)
            elif k == "X":
                pos = 0
            elif k == "T":
                n = int(v)
                wr += list(self.tx[pos:pos + n])
                pos += n
            elif k == "R":
                n = int(v)
                rx += self.buf[rd_ptr:rd_ptr + n]
                rd_ptr += n
            elif k == "B":
                busy.append(250)
                if cmd == 0x80 and hasattr(self, "pending") and not aborted:
                    (col, row), data = self.pending
                    pg = self._page(row)
                    for i, d in enumerate(data):
                        pg[col + i] &= d
                    del self.pending
        if rx:
            self.out.append("DATA " + rx.hex().upper())
        self.out.append("OK busy=" + ",".join(map(str, busy)))


@pytest.fixture
def pico(monkeypatch):
    geo = nandio.GEOMETRIES["w29n01hv"]
    fw = FakeFirmware(geo)
    import serial
    monkeypatch.setattr(serial, "Serial", lambda *a, **k: fw)
    monkeypatch.setattr(nandio.time, "sleep", lambda s: None)
    return nandio.PicoNand("FAKE", geo), fw


def test_protocol_roundtrip(pico):
    nand, fw = pico
    assert nand.read_id()[0] == 0xEF
    assert nand.onfi_param_page()[:4] == b"ONFI"
    assert not nand.is_factory_bad(5)
    _, ok = nand.erase(5)
    assert ok
    data = bytes(np.random.default_rng(0).integers(0, 256, 2112, dtype=np.uint8))
    _, ok = nand.program(nand.row(5, 3), data)
    assert ok and nand.read(nand.row(5, 3)) == data
    # row address bytes: block 5 page 3 -> row 323 = 0x0143 -> A43 A01
    prog = [t for t in fw.log if t[0] == "C80"][-1]
    assert prog[1:5] == ["A00", "A00", "A43", "A01"]
    # partial read with column offset
    assert nand.read(nand.row(5, 3), col=100, n=8) == data[100:108]
    # aborted program: RESET follows the delay token
    nand.program(nand.row(5, 4), b"\x00" * 2112, abort_us=150.5)
    seq = fw.log[-1]
    assert seq[-4:] == ["U150", "N62", "CFF", "B"]
    nand.set_features(0x89, b"\x03")
    assert nand.get_features(0x89) == b"\x03\0\0\0"
    nand.hynix_set_regs([0xCC, 0xBF], [0x10, 0xF0])
    assert fw.hynix == {0xCC: 0x10, 0xBF: 0xF0}
