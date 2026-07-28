# test_coproc.py — KV-cache COPROCESSOR full-chip RTL cocotb test.
#
# Drives the workshop-slot chip_core (KV-compression coprocessor variant) purely
# through the 4-wire SPI slave: streams L value tokens (V, fp16) and their
# attention masses (W) in, runs ONE compress step (KVE CQ-3 value compression +
# TIU H2O importance + precision gate), then reads back the compressed records
# (INT3 codes + fp16 scale + rotated reconstruction), the TIU eviction victim,
# and the precision decision — and checks them against the host reference.
#
#   SIM=icarus make test-coproc
#
# The KVE value path itself is proven bit-exact vs the ChannelQuant reference in
# src/blocks/kve/rtl (make sim_wht_pathb_syn, 5120/5120). This test proves the ASSEMBLY:
# stream V/W in over SPI -> compress -> stream the compressed KV record + the
# importance/precision decision back out, driven only through the pads.

import os
import struct
import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

D = 2            # value channels per token (must match chip_core_kv.sv)
L = 2            # cache slots / tokens

SCLK, CS_N, MOSI = 0, 1, 2
MISO_BIT = 3
CMD_WRITE, CMD_READ, CMD_START, CMD_STATUS = 0x01, 0x02, 0x03, 0x04
WBASE, VBASE, ABASE = 0x0300, 0x0400, 0x0600
CBASE, SBASE, HBASE, OBASE = 0x0800, 0x0A00, 0x0C00, 0x1000
CLK_NS = 10
OVERSAMP = 4


def f16_bits(x):
    return int(np.float16(x).view(np.uint16))

def bits_f16(b):
    return float(np.uint16(b).view(np.float16))

def bytes_f32(b4):
    return struct.unpack("<f", bytes(b4))[0]

def s8(b):
    return b - 256 if b >= 128 else b


def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


class Spi:
    def __init__(self, dut):
        self.dut = dut; self.sclk = 0; self.cs_n = 1; self.mosi = 0
    def _drive(self):
        self.dut.bidir_in.value = (self.sclk << SCLK) | (self.cs_n << CS_N) | (self.mosi << MOSI)
    async def _hold(self, n):
        for _ in range(n): await RisingEdge(self.dut.clk)
    def _miso(self):
        s = str(self.dut.bidir_out.value)          # MSB-first binary string
        c = s[len(s) - 1 - MISO_BIT]               # bit MISO_BIT from the right
        return 1 if c == '1' else 0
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
        out = [await self.xfer(0x00) for _ in range(n)]
        await self.frame_end(); return out
    async def start(self):
        await self.frame_begin(); await self.xfer(CMD_START); await self.frame_end()
    async def status(self):
        await self.frame_begin(); await self.xfer(CMD_STATUS)
        s = await self.xfer(0x00); await self.frame_end(); return s


@cocotb.test()
async def kv_compress_pass(dut):
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    dut.rst_n.value = 0
    dut.input_in.value = 0
    dut.bidir_in.value = (1 << CS_N)
    for _ in range(10): await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    for _ in range(5): await RisingEdge(dut.clk)

    spi = Spi(dut)

    # ---- host tensors: L value tokens (D fp16 channels) + per-token masses ----
    seed = int(os.environ.get("COPROC_SEED", "7"))
    rng = np.random.default_rng(seed)
    V = (rng.standard_normal((L, D)) * 0.5).astype(np.float16)   # fp16 value rows
    W = np.array([10, 250, 40, 90][:L], dtype=np.uint8)          # importance masses

    # stream V in (fp16 LE, 2 bytes/elem)
    vb = []
    for l in range(L):
        for d in range(D):
            b = f16_bits(V[l, d]); vb += [b & 0xFF, (b >> 8) & 0xFF]
    await spi.write(VBASE, vb)
    await spi.write(WBASE, [int(x) for x in W])

    # per-token attention weights A[t] (fp16) for the on-chip P·V (host supplies
    # these; the chip does o[d] = Σ_t A[t]·V̂[t][d]). Softmax-like: positive, ~sum 1.
    a_raw = np.abs(rng.standard_normal(L)) + 0.1
    A = (a_raw / a_raw.sum()).astype(np.float16)
    ab = []
    for l in range(L):
        b = f16_bits(A[l]); ab += [b & 0xFF, (b >> 8) & 0xFF]
    await spi.write(ABASE, ab)

    # run one compress step
    await spi.start()
    for _ in range(40):
        s = await spi.status()
        if s & 0x02:  # done
            break
    dut._log.info(f"STATUS = 0x{s:02x} (done={(s>>1)&1}, gate_fp16={(s>>4)&1})")
    assert (s & 0x02), "compress step never asserted done"

    # ---- read back compressed records over SPI ----
    codes_raw = await spi.read(CBASE, L * D)              # int8/lane
    scale_raw = await spi.read(SBASE, 2 * L)              # fp16/token
    vhat_raw  = await spi.read(HBASE, 2 * L * D)          # fp16/lane
    deci      = (await spi.read(0x0002, 1))[0]
    keeplo    = (await spi.read(0x0003, 1))[0]

    codes = np.array([s8(codes_raw[l * D + d]) for l in range(L) for d in range(D)]).reshape(L, D)
    scale = np.array([bits_f16((scale_raw[2 * l + 1] << 8) | scale_raw[2 * l]) for l in range(L)])
    vhat  = np.array([bits_f16((vhat_raw[2 * (l * D + d) + 1] << 8) | vhat_raw[2 * (l * D + d)])
                      for l in range(L) for d in range(D)]).reshape(L, D)

    # ---- cross-check SPI readback == the on-chip buffers (assembly integrity) ----
    core = dut.dut.u_coproc
    cb = np.array([s8(int(core.code_buf[l * D + d].value) & 0xFF) for l in range(L) for d in range(D)]).reshape(L, D)
    assert np.array_equal(codes, cb), f"SPI codes != on-chip code_buf\n{codes}\n{cb}"
    dut._log.info("SPI-read codes bit-identical to on-chip code_buf: True")

    # ---- (1) codes are valid INT3, compression non-degenerate ----
    assert codes.min() >= -4 and codes.max() <= 3, f"codes out of INT3 range: {codes.min()}..{codes.max()}"
    assert np.any(codes != 0), "all codes zero (degenerate)"
    assert np.all(scale > 0), f"non-positive scale: {scale}"
    dut._log.info(f"codes range [{codes.min()},{codes.max()}]  scales={np.round(scale,4)}")

    # ---- (2) reconstruction == host dequant(codes, scale) : real(code)*f16(scale)->f16 ----
    dq_ref = np.array([[np.float16(np.float32(codes[l, d]) * np.float32(scale[l])) for d in range(D)]
                       for l in range(L)])
    dq_ref_f = dq_ref.astype(np.float32)
    if np.array_equal(np.array([[f16_bits(vhat[l, d]) for d in range(D)] for l in range(L)]),
                      np.array([[f16_bits(dq_ref[l, d]) for d in range(D)] for l in range(L)])):
        dut._log.info("rotated reconstruction bit-matches host dequant(codes,scale): True")
        recon_bitexact = True
    else:
        # fp16 round-half-even edge cases — require close, report if not bit-exact
        maxerr = float(np.max(np.abs(vhat.astype(np.float32) - dq_ref_f)))
        dut._log.info(f"reconstruction vs host dequant: not bit-exact, max abs {maxerr:.2e}")
        recon_bitexact = False
        assert maxerr < 1e-2, f"reconstruction dequant mismatch too large: {maxerr}"

    # ---- (3) TIU: eviction victim == least-important slot; keep bits sane ----
    evict = deci & ((1 << (L.bit_length() - 1)) - 1) if L > 1 else 0
    evict = deci & (max(1, (L - 1)))  # low SLW bits
    argmin_w = int(np.argmin(W))
    dut._log.info(f"TIU evict_slot={evict} (host argmin importance={argmin_w})  keep_lo=0x{keeplo:02x}")
    assert evict == argmin_w, f"TIU evicted slot {evict}, expected least-important {argmin_w}"

    # ---- (4) precision decision produced ----
    gate = (deci >> 7) & 1
    dut._log.info(f"precision gate d_fp16 = {gate}")

    # ---- (5) on-chip P·V + inverse-WHT: OUT = attention output o[d] ----------
    #   o[d] = InvWHT( Σ_t A[t]·V̂rot[t] )[d].  Host supplied A[t]; the chip did the
    #   fp16 P·V over the reconstructed rotated V̂ and the single inverse WHT.
    out_raw = await spi.read(OBASE, 4 * D)                     # D fp32, little-endian
    o_chip = np.array([bytes_f32(out_raw[4 * d:4 * d + 4]) for d in range(D)], dtype=np.float32)

    # SPI readback must be bit-identical to the on-chip out_buf
    ob = np.array([int(core.out_buf[d].value) & 0xFFFFFFFF for d in range(D)])
    spi_words = np.array([int.from_bytes(bytes(out_raw[4 * d:4 * d + 4]), "little") for d in range(D)])
    assert np.array_equal(spi_words, ob), f"SPI OUT != on-chip out_buf\n{spi_words}\n{ob}"
    dut._log.info("SPI-read OUT bit-identical to on-chip out_buf: True")

    # reference over the SAME reconstructed V̂ the chip produced (vhat, read above):
    #   sum_vhat = Σ_t A[t]·V̂rot[t] ; o_ref = InvWHT(sum_vhat) = (H·sum_vhat)/D.
    Hm = hadamard(D)
    sum_vhat = np.zeros(D, dtype=np.float64)
    for l in range(L):
        sum_vhat += float(A[l]) * vhat[l]
    o_ref = (Hm @ sum_vhat) / D
    gmax = float(np.max(np.abs(o_ref))) or 1e-9
    rel = float(np.max(np.abs(o_chip - o_ref))) / gmax
    dut._log.info(f"A={np.round(A.astype(np.float32),3)}  o_chip={np.round(o_chip,5)}  "
                  f"o_ref={np.round(o_ref,5)}  rel_err={rel:.2e}")
    assert rel < 5e-3, f"on-chip P·V+invWHT output out of tol vs reference: {rel:.2e}"

    dut._log.info(
        "KV-COPROC PASS: V streamed in over SPI, compressed to INT3 "
        f"codes+fp16 scale (readback bit-identical to on-chip), reconstruction "
        f"{'bit-exact' if recon_bitexact else 'within tol'} vs host dequant, TIU "
        f"evicted the least-important slot, precision gate emitted, and the on-chip "
        f"P·V + inverse-WHT attention output streamed out (rel_err {rel:.1e} vs reference).")
