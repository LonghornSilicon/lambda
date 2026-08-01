# test_regadd.py — self-checking, multi-seed cocotb test for the regadd leaf.
# author: themoddedcube <themoddedcube@gmail.com>
#
# Convention demo (docs/rtl_conventions.md §4): testbenches are SELF-CHECKING
# (they assert against an independent golden, here plain Python integer add) and
# run MULTIPLE SEEDS so a pass is not a single lucky vector. The golden here is
# trivial on purpose; a real block imports the block's Python reference model
# from sw/reference_model/ instead of re-deriving the golden in the TB.
#
# Run:  make test MOD=regadd     (from docs/rtl_conventions_template/)

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

DATA_W = 16
MASK = (1 << DATA_W) - 1
LATENCY = 1  # matches `REGADD_LATENCY in include/regadd/regadd_params.svh


async def _reset(dut):
    dut.valid_in.value = 0
    dut.a.value = 0
    dut.b.value = 0
    dut.rst_n.value = 0
    # Hold reset a few clocks, then release on a clean edge.
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def _drive_and_check(dut, seed, n=64):
    """Feed n random operand pairs, checking each latency-aligned result."""
    rng = random.Random(seed)
    pipe = []  # in-flight expected (valid, sum) pairs, one per pipeline stage

    for _ in range(n):
        a = rng.randint(0, MASK)
        b = rng.randint(0, MASK)
        dut.a.value = a
        dut.b.value = b
        dut.valid_in.value = 1
        pipe.append((1, a + b))
        await RisingEdge(dut.clk)

        # Once the pipeline is primed, the output at this edge corresponds to
        # the input LATENCY cycles earlier.
        if len(pipe) > LATENCY:
            exp_valid, exp_sum = pipe.pop(0)
            got_valid = int(dut.valid_out.value)
            got_sum = int(dut.sum.value)
            assert got_valid == exp_valid, (
                f"seed={seed}: valid_out {got_valid} != {exp_valid}")
            assert got_sum == exp_sum, (
                f"seed={seed}: sum {got_sum} != {exp_sum} "
                f"(a+b={exp_sum & 0x1FFFF})")

    # Drain: valid should drop LATENCY cycles after valid_in goes low.
    dut.valid_in.value = 0
    for _ in range(LATENCY + 1):
        await RisingEdge(dut.clk)


@cocotb.test()
async def test_regadd_multiseed(dut):
    """Registered add is bit-exact vs Python golden across several seeds."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await _reset(dut)

    # Multi-seed: a pass must hold across independent random streams.
    seeds = [int(s) for s in os.environ.get("SEEDS", "1,2,3,4").split(",")]
    for seed in seeds:
        await _reset(dut)
        await _drive_and_check(dut, seed)

    dut._log.info(f"regadd OK across seeds {seeds}")
