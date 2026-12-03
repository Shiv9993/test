"""
Host-side NAND access, with two interchangeable backends:

  PicoNand  - talks to firmware/pico over USB serial (real chip)
  SimNand   - the physics simulator in sim/ (dry runs, same API)

Every experiment script takes  --sim  or  --port /dev/ttyACM0  (COM5 on
Windows) and runs unchanged on either.

Addressing: row = block * pages_per_block + page; column = byte in page.
Bit convention: 1 = erased / conducting, 0 = programmed.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "sim"))


# --------------------------------------------------------------------------
# Chip geometry presets. VERIFY AGAINST YOUR DATASHEET / ONFI PARAMETER PAGE.
# --------------------------------------------------------------------------
@dataclass
class Geometry:
    name: str
    page_bytes: int          # data + spare
    pages_per_block: int
    blocks: int
    col_cycles: int = 2
    row_cycles: int = 2

    @property
    def data_bytes(self) -> int:
        # spare area is 1/32 of the data area on all presets (2112 -> 2048)
        return self.page_bytes - self.page_bytes // 33


GEOMETRIES = {
    # 1 Gbit SLC, x8, 3.3 V, TSOP48
    "w29n01hv": Geometry("Winbond W29N01HV", 2112, 64, 1024, 2, 2),
    "k9f1g08u0": Geometry("Samsung K9F1G08U0x", 2112, 64, 1024, 2, 2),
    "mt29f1g08": Geometry("Micron MT29F1G08ABAEA", 2112, 64, 1024, 2, 2),
    # 2-4 Gbit SLC use 3 row cycles
    "slc-2g": Geometry("generic 2 Gbit SLC", 2112, 64, 2048, 2, 3),
    "slc-4g": Geometry("generic 4 Gbit SLC (4 KB page)", 4224, 64, 2048, 2, 3),
    # small geometry for fast simulation
    "sim-small": Geometry("simulator, small pages", 256, 64, 64, 2, 2),
}

MAKERS = {0xEC: "Samsung", 0xEF: "Winbond", 0x2C: "Micron", 0x98: "Toshiba/Kioxia",
          0xAD: "SK hynix", 0xC2: "Macronix", 0xC8: "GigaDevice", 0x01: "Spansion/Cypress",
          0x45: "SanDisk", 0x89: "Intel", 0x9B: "YMTC"}


class NandBase:
    geo: Geometry

    # helpers
    def row(self, block: int, page: int) -> int:
        return block * self.geo.pages_per_block + page

    def _col_bytes(self, col: int):
        return [(col >> (8 * i)) & 0xFF for i in range(self.geo.col_cycles)]

    def _row_bytes(self, row: int):
        return [(row >> (8 * i)) & 0xFF for i in range(self.geo.row_cycles)]

    def read_bits(self, row: int, n_cells: int | None = None) -> np.ndarray:
        bits = np.unpackbits(np.frombuffer(self.read(row), np.uint8), bitorder="little")
        return bits if n_cells is None else bits[:n_cells]

    def program_bits(self, row: int, bits, abort_us: float | None = None):
        data = np.packbits(np.asarray(bits, np.uint8), bitorder="little").tobytes()
        return self.program(row, data, abort_us=abort_us)

    def is_factory_bad(self, block: int) -> bool:
        """Factory bad-block marker: first spare byte of page 0 or 1 != 0xFF.
        Check BEFORE the first erase: erasing destroys the marker."""
        spare = self.geo.data_bytes
        for pg in (0, 1):
            if self.read(self.row(block, pg), col=spare, n=1)[0] != 0xFF:
                return True
        return False


# --------------------------------------------------------------------------
# Real hardware via the Pico firmware
# --------------------------------------------------------------------------
class PicoNand(NandBase):
    def __init__(self, port: str, geo: Geometry, baud: int = 115200, timeout: float = 5.0):
        import serial  # pyserial
        self.geo = geo
        self.s = serial.Serial(port, baud, timeout=timeout)
        time.sleep(0.2)
        self.s.reset_input_buffer()
        ln = self._line("PING")[0]
        assert ln.startswith("OK nandpico"), "firmware not answering"
        self.clk_hz = int(ln.split("clk=")[1]) if "clk=" in ln else 125_000_000

    def _line(self, cmd: str):
        self.s.write((cmd + "\n").encode())
        data = None
        while True:
            ln = self.s.readline().decode(errors="replace").strip()
            if not ln:
                raise TimeoutError(f"no reply to {cmd[:60]!r}")
            if ln.startswith("DATA "):
                data = bytes.fromhex(ln[5:])
            elif ln.startswith("OK"):
                return ln, data
            elif ln.startswith("ERR"):
                raise RuntimeError(f"{ln}  (command: {cmd[:60]})")

    def seq(self, *tokens):
        ln, data = self._line("SEQ " + " ".join(tokens))
        busy = [int(x) for x in ln.split("busy=")[1].split(",") if x] if "busy=" in ln else []
        return data, busy

    def _addr(self, col=None, row=None):
        t = []
        if col is not None:
            t += [f"A{b:02X}" for b in self._col_bytes(col)]
        if row is not None:
            t += [f"A{b:02X}" for b in self._row_bytes(row)]
        return t

    def write_enable(self, on: bool):
        self._line(f"WP {1 if on else 0}")

    # ---- public command set ---------------------------------------------
    def reset(self):
        return self.seq("CFF", "B")

    def read_id(self, addr: int = 0x00, n: int = 8) -> bytes:
        return self.seq("C90", f"A{addr:02X}", f"R{n}")[0]

    def onfi_param_page(self) -> bytes | None:
        if self.read_id(0x20, 4) != b"ONFI":
            return None
        return self.seq("CEC", "A00", "B", "R256")[0]

    def jedec_param_page(self) -> bytes | None:
        """JESD230 parameter page (READ PARAMETER PAGE, address 0x40). Gives
        the geometry of JEDEC-ID parts such as SK hynix 1x-nm MLC."""
        if self.read_id(0x40, 5) != b"JEDEC":
            return None
        return self.seq("CEC", "A40", "B", "R512")[0]

    def status(self) -> int:
        return self.seq("C70", "R1")[0][0]

    def erase(self, block: int):
        self.write_enable(True)
        data, busy = self.seq("C60", *self._addr(row=self.row(block, 0)), "CD0", "B", "C70", "R1")
        return busy[0], not (data[0] & 1)

    def program(self, row: int, data: bytes, col: int = 0, abort_us: float | None = None):
        self.write_enable(True)
        self._line("TXCLR")
        for i in range(0, len(data), 2048):
            self._line("TX " + data[i:i + 2048].hex())
        toks = ["C80", *self._addr(col, row), "X", f"T{len(data)}", "C10"]
        if abort_us is None:
            d, busy = self.seq(*toks, "B", "C70", "R1")
            return busy[0], not (d[0] & 1)
        whole = int(abort_us)
        frac_cycles = int((abort_us - whole) * self.clk_hz / 1e6)   # sub-us part
        toks += [f"U{whole}"] + ([f"N{frac_cycles}"] if frac_cycles else []) + ["CFF", "B"]
        self.seq(*toks)
        return abort_us, None

    def read(self, row: int, col: int = 0, n: int | None = None) -> bytes:
        n = self.geo.page_bytes - col if n is None else n
        return self.seq("C00", *self._addr(col, row), "C30", "B", f"R{n}")[0]

    def get_features(self, addr: int) -> bytes:
        return self.seq("CEE", f"A{addr:02X}", "B", "R4")[0]

    def set_features(self, addr: int, p: bytes):
        p = bytes(p).ljust(4, b"\0")
        return self.seq("CEF", f"A{addr:02X}", *[f"W{b:02X}" for b in p], "B")

    def hynix_set_regs(self, regs, values):
        """SK hynix 'set parameters' (Linux nand_hynix.c): 0x36, then for
        each register one address cycle + one data byte, then 0x16 to apply.
        These are volatile read-level registers (read-retry)."""
        toks = ["C36"]
        for r, v in zip(regs, values):
            toks += [f"A{r:02X}", f"W{v:02X}"]
        toks += ["C16"]
        return self.seq(*toks)

    def hynix_read_retry_otp(self, page: int = 0x21F, size: int = 784) -> bytes:
        """Back up the factory read-retry table of an SK hynix 1x-nm MLC.
        Exact sequence used by Linux (nand_hynix.c, hynix_read_rr_otp) on
        every boot; second known location is page 0x200, size 528.
        Do this ONCE and keep the file before experimenting with registers."""
        z = self._addr(0, page)
        data, _ = self.seq("CFF", "B", "C36", "A38", "W52", "C16", "C17", "C04", "C19",
                           "C00", *z, "C30", "B", f"R{size}",
                           "CFF", "B", "C36", "A38", "W00", "C16",
                           "C00", *self._addr(0, 0), "C30", "B")
        return data


# --------------------------------------------------------------------------
# Simulator backend
# --------------------------------------------------------------------------
class SimNand(NandBase):
    """Same API on top of sim/nand_physics.NandArray. Read-level control is
    exposed as set_vref_mv() (on hardware it depends on the vendor)."""

    def __init__(self, geo: Geometry | None = None, seed: int = 0, **param_overrides):
        from nand_physics import NandArray, NandParams
        self.geo = geo or GEOMETRIES["sim-small"]
        p = NandParams(page_bytes=self.geo.page_bytes,
                       pages_per_block=self.geo.pages_per_block,
                       n_blocks=self.geo.blocks, **param_overrides)
        self.arr = NandArray(p, seed=seed)
        self._features = {}

    def reset(self):
        return None, [5]

    def read_id(self, addr: int = 0x00, n: int = 8) -> bytes:
        if addr == 0x20:
            return b"SIM\0"[:n]
        return bytes([0x53, 0x49, 0x4D, 0x01, 0x00, 0, 0, 0])[:n]

    def onfi_param_page(self):
        return None

    def status(self) -> int:
        return 0xE0

    def erase(self, block: int):
        return self.arr.erase(block), True

    def program(self, row: int, data: bytes, col: int = 0, abort_us: float | None = None):
        assert col == 0, "sim backend programs whole pages"
        from nand_physics import bytes_to_bits
        data = bytes(data).ljust(self.geo.page_bytes, b"\xff")   # unsent bytes stay erased
        bits = bytes_to_bits(data, self.arr.p.cells_per_page)
        busy, ok = self.arr.program(row, bits, abort_us=abort_us)
        return busy, (None if abort_us is not None else ok)

    def read(self, row: int, col: int = 0, n: int | None = None) -> bytes:
        from nand_physics import bits_to_bytes
        b = bits_to_bytes(self.arr.read(row))
        n = len(b) - col if n is None else n
        return b[col:col + n]

    def get_features(self, addr: int) -> bytes:
        return self._features.get(addr, b"\0\0\0\0")

    def set_features(self, addr: int, p: bytes):
        self._features[addr] = bytes(p).ljust(4, b"\0")

    def set_vref_mv(self, mv: float):
        self.arr.vref_offset = mv / 1000.0


# --------------------------------------------------------------------------
def add_backend_args(ap):
    ap.add_argument("--sim", action="store_true", help="use the simulator")
    ap.add_argument("--port", help="serial port of the Pico (e.g. /dev/ttyACM0, COM5)")
    ap.add_argument("--chip", default=None, choices=sorted(GEOMETRIES),
                    help="geometry preset (default: w29n01hv, or sim-small with --sim)")
    ap.add_argument("--seed", type=int, default=0)


def open_backend(args) -> NandBase:
    if args.sim:
        return SimNand(GEOMETRIES[args.chip or "sim-small"], seed=args.seed)
    if not args.port:
        raise SystemExit("give --port /dev/ttyACM0 (or COM5), or --sim")
    return PicoNand(args.port, GEOMETRIES[args.chip or "w29n01hv"])
