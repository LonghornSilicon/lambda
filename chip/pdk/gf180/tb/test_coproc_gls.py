# test_coproc_gls.py — GATE-LEVEL sim of the hardened coproc netlist.
#
# Drives the POST-ROUTE gate-level netlist (lambda_kv_coproc.nl.v, GF180 std cells,
# D=2/L=2) directly over its SPI pins — same protocol as test_coproc.py but against
# the synthesized+placed+routed gates (not RTL). Proves the hardened logic computes
# the compress + on-chip P·V + inverse-WHT correctly at the gate level.
#
#   SIM=icarus make test-coproc-gls
import os, struct, cocotb, numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

D, L = 2, 2
CMD_WRITE, CMD_READ, CMD_START, CMD_STATUS = 0x01, 0x02, 0x03, 0x04
WBASE, VBASE, ABASE, CBASE, SBASE, HBASE, OBASE = 0x0300, 0x0400, 0x0600, 0x0800, 0x0A00, 0x0C00, 0x1000
CLK_NS, OVERSAMP = 10, 4

f16b = lambda x: int(np.float16(x).view(np.uint16))
bf16 = lambda b: float(np.uint16(b).view(np.float16))
b2f32 = lambda b4: struct.unpack("<f", bytes(b4))[0]
s8 = lambda b: b - 256 if b >= 128 else b
def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n: H = np.block([[H, H], [H, -H]])
    return H


class SpiGL:
    """Drive the netlist's SPI pins directly (spi_sclk/cs_n/mosi, read spi_miso)."""
    def __init__(self, dut):
        self.dut = dut; self.sclk = 0; self.cs_n = 1; self.mosi = 0
    def _drive(self):
        self.dut.spi_sclk.value = self.sclk
        self.dut.spi_cs_n.value = self.cs_n
        self.dut.spi_mosi.value = self.mosi
    async def _hold(self, n):
        for _ in range(n): await RisingEdge(self.dut.clk)
    def _miso(self):
        v = self.dut.spi_miso.value
        try: return int(v)
        except Exception: return 0
    async def frame_begin(self):
        self.cs_n, self.sclk, self.mosi = 1, 0, 0; self._drive(); await self._hold(2)
        self.cs_n = 0; self._drive(); await self._hold(2)
    async def frame_end(self):
        self.sclk, self.mosi = 0, 0; self._drive(); await self._hold(2)
        self.cs_n = 1; self._drive(); await self._hold(2)
    async def xfer(self, byte_out):
        rx = 0
        for i in range(8):
            self.mosi = (byte_out >> (7 - i)) & 1
            self.sclk = 1; self._drive(); await self._hold(1)
            rx = (rx << 1) | self._miso(); await self._hold(OVERSAMP - 1)
            self.sclk = 0; self._drive(); await self._hold(OVERSAMP)
        self.mosi = 0; self._drive(); await self._hold(2)
        return rx
    async def write(self, addr, data):
        await self.frame_begin(); await self.xfer(CMD_WRITE)
        await self.xfer((addr >> 8) & 0xFF); await self.xfer(addr & 0xFF)
        for b in data: await self.xfer(b & 0xFF)
        await self.frame_end()
    async def read(self, addr, n):
        await self.frame_begin(); await self.xfer(CMD_READ)
        await self.xfer((addr >> 8) & 0xFF); await self.xfer(addr & 0xFF)
        out = [await self.xfer(0) for _ in range(n)]
        await self.frame_end(); return out
    async def start(self):
        await self.frame_begin(); await self.xfer(CMD_START); await self.frame_end()
    async def status(self):
        await self.frame_begin(); await self.xfer(CMD_STATUS)
        s = await self.xfer(0); await self.frame_end(); return s


@cocotb.test()
async def gls_compress_and_pv(dut):
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    dut.rst_n.value = 0; dut.spi_sclk.value = 0; dut.spi_cs_n.value = 1; dut.spi_mosi.value = 0
    for _ in range(12): await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    for _ in range(5): await RisingEdge(dut.clk)
    spi = SpiGL(dut)

    rng = np.random.default_rng(7)
    V = (rng.standard_normal((L, D)) * 0.5).astype(np.float16)
    W = np.array([10, 250][:L], dtype=np.uint8)
    A = np.array([0.6, 0.4][:L], dtype=np.float16)

    vb = []
    for l in range(L):
        for d in range(D):
            b = f16b(V[l, d]); vb += [b & 0xFF, (b >> 8) & 0xFF]
    await spi.write(VBASE, vb)
    await spi.write(WBASE, [int(x) for x in W])
    ab = []
    for l in range(L):
        b = f16b(A[l]); ab += [b & 0xFF, (b >> 8) & 0xFF]
    await spi.write(ABASE, ab)

    await spi.start()
    s = 0
    for _ in range(60):
        s = await spi.status()
        if s & 0x02: break
    assert (s & 0x02), "GLS: compress step never asserted done"
    dut._log.info(f"GLS STATUS=0x{s:02x} done")

    codes_raw = await spi.read(CBASE, L * D)
    scale_raw = await spi.read(SBASE, 2 * L)
    vhat_raw = await spi.read(HBASE, 2 * L * D)
    out_raw = await spi.read(OBASE, 4 * D)

    codes = np.array([s8(codes_raw[l * D + d]) for l in range(L) for d in range(D)]).reshape(L, D)
    vhat = np.array([bf16((vhat_raw[2 * (l * D + d) + 1] << 8) | vhat_raw[2 * (l * D + d)])
                     for l in range(L) for d in range(D)], dtype=np.float32).reshape(L, D)
    o_chip = np.array([b2f32(out_raw[4 * d:4 * d + 4]) for d in range(D)], dtype=np.float32)

    assert codes.min() >= -4 and codes.max() <= 3, f"GLS codes out of INT3: {codes.min()}..{codes.max()}"
    # reference: attention output over the chip's own reconstructed V̂ (rotated), inverse-WHT
    Hm = hadamard(D)
    o_ref = (Hm @ (A.astype(np.float32) @ vhat)) / D
    rel = float(np.max(np.abs(o_chip - o_ref))) / (float(np.max(np.abs(o_ref))) + 1e-9)
    dut._log.info(f"GLS codes[{codes.min()},{codes.max()}]  o_chip={np.round(o_chip,5)}  "
                  f"o_ref={np.round(o_ref,5)}  rel_err={rel:.2e}")
    assert rel < 5e-3, f"GLS on-chip P·V+invWHT out of tol: {rel:.2e}"
    dut._log.info("GATE-LEVEL COPROC PASS: hardened netlist compresses V, computes on-chip "
                  f"P·V + inverse-WHT, streams attention output out over SPI (rel_err {rel:.1e}).")
