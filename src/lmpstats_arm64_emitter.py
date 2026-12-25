#!/usr/bin/env python3
"""Raw Python-emitted AArch64 + NEON Mach-O compiler for NYISO LMP Analytics.

Emits a standalone 64-bit Apple Silicon Mach-O executable (`dist/lmpstats_arm64`)
with ZERO libc/libm imports (`nm -u` empty, `otool -L` empty), direct XNU
syscalls (`open`, `read`, `fstat64`, `ftruncate`, `mmap`, `munmap`, `close`,
`exit`), live `CNTFRQ_EL0`/`CNTVCT_EL0` hardware cycle timing, private anonymous
`read()` copy (no TOCTOU or SIGBUS), strict input and post-compute output
IEEE-754 `0x7FF` finiteness validation, fd-based `(st_dev, st_ino)` aliasing
guard before deferred `ftruncate`, checked `munmap`/`close` cleanup, genuine
`.2d` NEON vectorization (including 8-accumulator, 16-double/iter centered
rolling spread volatility), and SplitMix64 moving-block bootstrap.
"""

import argparse
import hashlib
import os
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "dist" / "lmpstats_arm64"

# XNU macOS ARM64 syscall numbers
SYS_EXIT = 1
SYS_READ = 3
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

O_RDONLY = 0x0
O_RDWR_CREAT = 0x202
PROT_READ = 0x1
PROT_RW = 0x3
MAP_SHARED = 0x1
MAP_PRIVATE = 0x2
MAP_PRIV_ANON = 0x1002
EINTR = 4
S_IFMT = 0xF000
S_IFREG = 0x8000

MAGIC_IN = 0x31504D4C   # "LMP1"
MAGIC_OUT = 0x4F504D4C  # "LMPO"

# Ctx offsets relative to x19 (640 bytes total on stack, 16-byte aligned)
CTX_SIZE = 0x280
CTX = {
    "argv1": 0x00,
    "argv2": 0x08,
    "freq": 0x10,
    "t_total_start": 0x18,
    "t_comp_start": 0x20,
    "in_fd": 0x28,
    "out_fd": 0x30,
    "expected_in": 0x38,
    "in_map": 0x40,
    "out_bytes": 0x48,
    "out_map": 0x50,
    "scratch_bytes": 0x58,
    "scratch": 0x60,
    "Z": 0x68,
    "T": 0x70,
    "B": 0x78,
    "L": 0x80,
    "seed": 0x88,
    "t1": 0x90,
    "t2": 0x98,
    "eps": 0xA0,
    "P": 0xA8,
    "r168_len": 0xB0,
    "r720_len": 0xB8,
    "M": 0xC0,
    "K": 0xC8,
    "lbmp": 0xD0,
    "mcl": 0xD8,
    "cong": 0xE0,
    "load": 0xE8,
    "solar": 0xF0,
    "wind": 0xF8,
    "sort_buf": 0x100,
    "spread_buf": 0x108,
    "pref_buf": 0x110,
    "blk_P": 0x118,
    "blk_S": 0x120,
    "blk_SP": 0x128,
    "blk_WP": 0x130,
    "blk_W": 0x138,
    "boot_idx": 0x140,
    "boot_mean_P": 0x148,
    "boot_solar_cr": 0x150,
    "boot_wind_cr": 0x158,
    "zstats": 0x160,
    "pstats": 0x168,
    "roll168_all": 0x170,
    "roll720_all": 0x178,
    "sum_W": 0x180,
    "inv_T": 0x188,
    "inv_Tm1": 0x190,
    "in_st_dev": 0x198,
    "in_st_ino": 0x1A0,
    "in_st_size": 0x1A8,
    "in_alloc": 0x1B0,
    "out_alloc": 0x1B8,
    "out_stage": 0x1C0,
    "valid_s_cnt": 0x1C8,
    "valid_w_cnt": 0x1D0,
    "t_comp_end": 0x1D8,
    "stat_tmp": 0x1E0,  # 160 bytes scratch (fstat64 / InHeader / temp save)
}

# Constants table layout (9 doubles = 72 bytes)
CONST_DOUBLES = [
    1.0,    # +0x00
    3.0,    # +0x08
    0.01,   # +0x10
    0.025,  # +0x18
    0.05,   # +0x20
    0.50,   # +0x28
    0.95,   # +0x30
    0.975,  # +0x38
    0.99,   # +0x40
]
C_OFF = {
    "1.0": 0x00,
    "3.0": 0x08,
    "0.01": 0x10,
    "0.025": 0x18,
    "0.05": 0x20,
    "0.50": 0x28,
    "0.95": 0x30,
    "0.975": 0x38,
    "0.99": 0x40,
}

# Condition codes
COND = {
    "eq": 0x0, "ne": 0x1, "cs": 0x2, "hs": 0x2, "cc": 0x3, "lo": 0x3,
    "mi": 0x4, "pl": 0x5, "vs": 0x6, "vc": 0x7, "hi": 0x8, "ls": 0x9,
    "ge": 0xA, "lt": 0xB, "gt": 0xC, "le": 0xD, "al": 0xE,
}


def _chk_gp(r: int) -> int:
    if not (0 <= r <= 30) or r == 18:
        raise ValueError(f"Illegal GP register r{r} (x18 and reg-31 forbidden in GP slot)")
    return r


def _chk_v(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Illegal FP/NEON register v{v}")
    return v


class A64:
    """Minimal, audited ARM64 + NEON assembler with strict register hygiene."""

    def __init__(self) -> None:
        self.code = bytearray()
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []

    def pc(self) -> int:
        return len(self.code)

    def emit(self, word: int) -> None:
        self.code.extend(struct.pack("<I", word & 0xFFFFFFFF))

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label {name}")
        self.labels[name] = self.pc()

    def align(self, n: int) -> None:
        while len(self.code) % n != 0:
            self.code.append(0)

    def emit_f64_data(self, values: list[float]) -> None:
        self.align(8)
        for v in values:
            self.code.extend(struct.pack("<d", v))

    # --- Basic GP instructions ---
    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gp(rd)
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        hw = shift // 16
        self.emit(0xD2800000 | (hw << 21) | (imm16 << 5) | rd)

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gp(rd)
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        hw = shift // 16
        self.emit(0xF2800000 | (hw << 21) | (imm16 << 5) | rd)

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gp(rd)
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        hw = shift // 16
        self.emit(0x92800000 | (hw << 21) | (imm16 << 5) | rd)

    def mov_imm64(self, rd: int, val: int) -> None:
        _chk_gp(rd)
        val &= 0xFFFFFFFFFFFFFFFF
        if val == 0xFFFFFFFFFFFFFFFF:
            self.movn(rd, 0, 0)
            return
        chunks = [(val >> s) & 0xFFFF for s in (0, 16, 32, 48)]
        first = True
        for i, c in enumerate(chunks):
            if c != 0:
                if first:
                    self.movz(rd, c, i * 16)
                    first = False
                else:
                    self.movk(rd, c, i * 16)
        if first:
            self.movz(rd, 0, 0)

    def mov(self, rd: int, rm: int) -> None:
        _chk_gp(rd)
        _chk_gp(rm)
        self.emit(0xAA0003E0 | (rm << 16) | rd)

    def add_imm(self, rd: int, rn: int, imm12: int) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        assert 0 <= imm12 <= 0xFFF
        self.emit(0x91000000 | (imm12 << 10) | (rn << 5) | rd)

    def sub_imm(self, rd: int, rn: int, imm12: int) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xD1000000 | (imm12 << 10) | (rn << 5) | rd)

    def subs_imm(self, rd: int, rn: int, imm12: int) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xF1000000 | (imm12 << 10) | (rn << 5) | rd)

    def add(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        _chk_gp(rm)
        assert 0 <= lsl <= 63
        self.emit(0x8B000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def sub(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        _chk_gp(rm)
        assert 0 <= lsl <= 63
        self.emit(0xCB000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def mul(self, rd: int, rn: int, rm: int) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        _chk_gp(rm)
        self.emit(0x9B007C00 | (rm << 16) | (rn << 5) | rd)

    def udiv(self, rd: int, rn: int, rm: int) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        _chk_gp(rm)
        self.emit(0x9AC00800 | (rm << 16) | (rn << 5) | rd)

    def msub(self, rd: int, rn: int, rm: int, ra: int) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        _chk_gp(rm)
        _chk_gp(ra)
        self.emit(0x9B008000 | (rm << 16) | (ra << 10) | (rn << 5) | rd)

    def and_r(self, rd: int, rn: int, rm: int) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        _chk_gp(rm)
        self.emit(0x8A000000 | (rm << 16) | (rn << 5) | rd)

    def orr_r(self, rd: int, rn: int, rm: int) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        _chk_gp(rm)
        self.emit(0xAA000000 | (rm << 16) | (rn << 5) | rd)

    def eor_r(self, rd: int, rn: int, rm: int) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        _chk_gp(rm)
        self.emit(0xCA000000 | (rm << 16) | (rn << 5) | rd)

    def lsr_imm(self, rd: int, rn: int, shift: int) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        assert 1 <= shift <= 63
        self.emit(0xD340FC00 | (shift << 16) | (rn << 5) | rd)

    def lsl_imm(self, rd: int, rn: int, shift: int) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        assert 1 <= shift <= 63
        immr = (-shift) & 63
        imms = 63 - shift
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (rn << 5) | rd)

    def cmp(self, rn: int, rm: int) -> None:
        _chk_gp(rn)
        _chk_gp(rm)
        self.emit(0xEB00001F | (rm << 16) | (rn << 5))

    def cmp_imm(self, rn: int, imm12: int) -> None:
        _chk_gp(rn)
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xF100001F | (imm12 << 10) | (rn << 5))

    def csel(self, rd: int, rn: int, rm: int, cond: str) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        _chk_gp(rm)
        self.emit(0x9A800000 | (rm << 16) | (COND[cond] << 12) | (rn << 5) | rd)

    def cinc(self, rd: int, rn: int, cond: str) -> None:
        _chk_gp(rd)
        _chk_gp(rn)
        inv = COND[cond] ^ 1
        self.emit(0x9A800400 | (rn << 16) | (inv << 12) | (rn << 5) | rd)

    # --- Stack-explicit helpers (ONLY place reg-31=SP is emitted) ---
    def sub_sp(self, imm12: int) -> None:
        assert imm12 % 16 == 0 and 0 <= imm12 <= 0xFFF
        self.emit(0xD10003FF | (imm12 << 10))

    def add_sp(self, imm12: int) -> None:
        assert imm12 % 16 == 0 and 0 <= imm12 <= 0xFFF
        self.emit(0x910003FF | (imm12 << 10))

    def mov_from_sp(self, rd: int) -> None:
        _chk_gp(rd)
        self.emit(0x910003E0 | rd)

    def stp_pre_sp(self, rt1: int, rt2: int, imm: int) -> None:
        _chk_gp(rt1)
        _chk_gp(rt2)
        assert imm % 8 == 0 and -512 <= imm <= 504
        imm7 = (imm // 8) & 0x7F
        self.emit(0xA98003E0 | (imm7 << 15) | (rt2 << 10) | rt1)

    def ldp_post_sp(self, rt1: int, rt2: int, imm: int) -> None:
        _chk_gp(rt1)
        _chk_gp(rt2)
        assert imm % 8 == 0 and -512 <= imm <= 504
        imm7 = (imm // 8) & 0x7F
        self.emit(0xA8C003E0 | (imm7 << 15) | (rt2 << 10) | rt1)

    def stp_sp(self, rt1: int, rt2: int, off: int) -> None:
        _chk_gp(rt1)
        _chk_gp(rt2)
        assert off % 8 == 0 and 0 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA90003E0 | (imm7 << 15) | (rt2 << 10) | rt1)

    def ldp_sp(self, rt1: int, rt2: int, off: int) -> None:
        _chk_gp(rt1)
        _chk_gp(rt2)
        assert off % 8 == 0 and 0 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA94003E0 | (imm7 << 15) | (rt2 << 10) | rt1)

    # --- Memory load/store (GP & FP & NEON) ---
    def ldr(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gp(rt)
        _chk_gp(rn)
        assert off % 8 == 0 and 0 <= off <= 32760
        self.emit(0xF9400000 | ((off // 8) << 10) | (rn << 5) | rt)

    def str_(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gp(rt)
        _chk_gp(rn)
        assert off % 8 == 0 and 0 <= off <= 32760
        self.emit(0xF9000000 | ((off // 8) << 10) | (rn << 5) | rt)

    def ldr_w(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gp(rt)
        _chk_gp(rn)
        assert off % 4 == 0 and 0 <= off <= 16380
        self.emit(0xB9400000 | ((off // 4) << 10) | (rn << 5) | rt)

    def ldr_h(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gp(rt)
        _chk_gp(rn)
        assert off % 2 == 0 and 0 <= off <= 8190
        self.emit(0x79400000 | ((off // 2) << 10) | (rn << 5) | rt)

    def str_w(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gp(rt)
        _chk_gp(rn)
        assert off % 4 == 0 and 0 <= off <= 16380
        self.emit(0xB9000000 | ((off // 4) << 10) | (rn << 5) | rt)

    def ldr_idx8(self, rt: int, rn: int, rm: int) -> None:
        _chk_gp(rt)
        _chk_gp(rn)
        _chk_gp(rm)
        self.emit(0xF8607800 | (rm << 16) | (rn << 5) | rt)

    def str_idx8(self, rt: int, rn: int, rm: int) -> None:
        _chk_gp(rt)
        _chk_gp(rn)
        _chk_gp(rm)
        self.emit(0xF8207800 | (rm << 16) | (rn << 5) | rt)

    def ldp_x_post(self, rt1: int, rt2: int, rn: int, imm: int = 16) -> None:
        _chk_gp(rt1)
        _chk_gp(rt2)
        _chk_gp(rn)
        assert imm % 8 == 0 and -512 <= imm <= 504
        imm7 = (imm // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def ldr_d(self, dt: int, rn: int, off: int = 0) -> None:
        _chk_v(dt)
        _chk_gp(rn)
        assert off % 8 == 0 and 0 <= off <= 32760
        self.emit(0xFD400000 | ((off // 8) << 10) | (rn << 5) | dt)

    def str_d(self, dt: int, rn: int, off: int = 0) -> None:
        _chk_v(dt)
        _chk_gp(rn)
        assert off % 8 == 0 and 0 <= off <= 32760
        self.emit(0xFD000000 | ((off // 8) << 10) | (rn << 5) | dt)

    def ldr_d_post(self, dt: int, rn: int, imm: int = 8) -> None:
        _chk_v(dt)
        _chk_gp(rn)
        assert -256 <= imm <= 255
        self.emit(0xFC400400 | ((imm & 0x1FF) << 12) | (rn << 5) | dt)

    def str_d_post(self, dt: int, rn: int, imm: int = 8) -> None:
        _chk_v(dt)
        _chk_gp(rn)
        assert -256 <= imm <= 255
        self.emit(0xFC000400 | ((imm & 0x1FF) << 12) | (rn << 5) | dt)

    def ldr_d_idx8(self, dt: int, rn: int, rm: int) -> None:
        _chk_v(dt)
        _chk_gp(rn)
        _chk_gp(rm)
        self.emit(0xFC607800 | (rm << 16) | (rn << 5) | dt)

    def str_d_idx8(self, dt: int, rn: int, rm: int) -> None:
        _chk_v(dt)
        _chk_gp(rn)
        _chk_gp(rm)
        self.emit(0xFC207800 | (rm << 16) | (rn << 5) | dt)

    def ldr_q(self, qt: int, rn: int, off: int = 0) -> None:
        _chk_v(qt)
        _chk_gp(rn)
        assert off % 16 == 0 and 0 <= off <= 65520
        self.emit(0x3DC00000 | ((off // 16) << 10) | (rn << 5) | qt)

    def str_q(self, qt: int, rn: int, off: int = 0) -> None:
        _chk_v(qt)
        _chk_gp(rn)
        assert off % 16 == 0 and 0 <= off <= 65520
        self.emit(0x3D800000 | ((off // 16) << 10) | (rn << 5) | qt)

    def ldr_q_post(self, qt: int, rn: int, imm: int = 16) -> None:
        _chk_v(qt)
        _chk_gp(rn)
        assert -256 <= imm <= 255
        self.emit(0x3CC00400 | ((imm & 0x1FF) << 12) | (rn << 5) | qt)

    def str_q_post(self, qt: int, rn: int, imm: int = 16) -> None:
        _chk_v(qt)
        _chk_gp(rn)
        assert -256 <= imm <= 255
        self.emit(0x3C800400 | ((imm & 0x1FF) << 12) | (rn << 5) | qt)

    def ldp_q_post(self, qt1: int, qt2: int, rn: int, imm: int = 32) -> None:
        _chk_v(qt1)
        _chk_v(qt2)
        _chk_gp(rn)
        assert imm % 16 == 0 and -1024 <= imm <= 1008
        imm7 = (imm // 16) & 0x7F
        self.emit(0xACC00000 | (imm7 << 15) | (qt2 << 10) | (rn << 5) | qt1)

    def stp_q_post(self, qt1: int, qt2: int, rn: int, imm: int = 32) -> None:
        _chk_v(qt1)
        _chk_v(qt2)
        _chk_gp(rn)
        assert imm % 16 == 0 and -1024 <= imm <= 1008
        imm7 = (imm // 16) & 0x7F
        self.emit(0xAC800000 | (imm7 << 15) | (qt2 << 10) | (rn << 5) | qt1)

    def ldp_q(self, qt1: int, qt2: int, rn: int, off: int = 0) -> None:
        _chk_v(qt1)
        _chk_v(qt2)
        _chk_gp(rn)
        assert off % 16 == 0 and -1024 <= off <= 1008
        imm7 = (off // 16) & 0x7F
        self.emit(0xAD400000 | (imm7 << 15) | (qt2 << 10) | (rn << 5) | qt1)

    # --- Scalar FP (double) ---
    def fadd_d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x1E602800 | (m << 16) | (n << 5) | d)

    def fsub_d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x1E603800 | (m << 16) | (n << 5) | d)

    def fmul_d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x1E600800 | (m << 16) | (n << 5) | d)

    def fdiv_d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x1E601800 | (m << 16) | (n << 5) | d)

    def fmadd_d(self, d: int, n: int, m: int, a: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m); _chk_v(a)
        self.emit(0x1F400000 | (m << 16) | (a << 10) | (n << 5) | d)

    def fsqrt_d(self, d: int, n: int) -> None:
        _chk_v(d); _chk_v(n)
        self.emit(0x1E61C000 | (n << 5) | d)

    def fabs_d(self, d: int, n: int) -> None:
        _chk_v(d); _chk_v(n)
        self.emit(0x1E60C000 | (n << 5) | d)

    def fmov_d(self, d: int, n: int) -> None:
        _chk_v(d); _chk_v(n)
        self.emit(0x1E604000 | (n << 5) | d)

    def fmov_d_from_x(self, d: int, xn: int) -> None:
        _chk_v(d); _chk_gp(xn)
        self.emit(0x9E670000 | (xn << 5) | d)

    def fmov_d_zero(self, d: int) -> None:
        _chk_v(d)
        self.emit(0x9E6703E0 | d)

    def ucvtf_d(self, d: int, xn: int) -> None:
        _chk_v(d); _chk_gp(xn)
        self.emit(0x9E630000 | (xn << 5) | d)

    def fcvtzu_x_d(self, xd: int, dn: int) -> None:
        _chk_gp(xd); _chk_v(dn)
        self.emit(0x9E790000 | (dn << 5) | xd)

    def fcmp_d(self, n: int, m: int) -> None:
        _chk_v(n); _chk_v(m)
        self.emit(0x1E602000 | (m << 16) | (n << 5))

    def fcmp_d_zero(self, n: int) -> None:
        _chk_v(n)
        self.emit(0x1E602008 | (n << 5))

    def fmin_d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x1E605800 | (m << 16) | (n << 5) | d)

    def fmax_d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x1E604800 | (m << 16) | (n << 5) | d)

    def fcsel_d(self, d: int, n: int, m: int, cond: str) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x1E600C00 | (m << 16) | (COND[cond] << 12) | (n << 5) | d)

    # --- NEON .2d / .16b vector ops ---
    def fadd_2d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x4E60D400 | (m << 16) | (n << 5) | d)

    def fsub_2d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x4EE0D400 | (m << 16) | (n << 5) | d)

    def fmul_2d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x6E60DC00 | (m << 16) | (n << 5) | d)

    def fmla_2d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x4E60CC00 | (m << 16) | (n << 5) | d)

    def fmin_2d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x4EE0F400 | (m << 16) | (n << 5) | d)

    def fmax_2d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x4E60F400 | (m << 16) | (n << 5) | d)

    def faddp_d(self, d: int, n: int) -> None:
        _chk_v(d); _chk_v(n)
        self.emit(0x7E70D800 | (n << 5) | d)

    def fminp_d(self, d: int, n: int) -> None:
        _chk_v(d); _chk_v(n)
        self.emit(0x7EF0F800 | (n << 5) | d)

    def fmaxp_d(self, d: int, n: int) -> None:
        _chk_v(d); _chk_v(n)
        self.emit(0x7E70F800 | (n << 5) | d)

    def fcmlt_2d_zero(self, d: int, n: int) -> None:
        _chk_v(d); _chk_v(n)
        self.emit(0x4EE0E800 | (n << 5) | d)

    def fcmgt_2d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x6EE0E400 | (m << 16) | (n << 5) | d)

    def cmeq_2d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x6EE08C00 | (m << 16) | (n << 5) | d)

    def and_16b(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x4E201C00 | (m << 16) | (n << 5) | d)

    def orr_16b(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x4EA01C00 | (m << 16) | (n << 5) | d)

    def eor_16b(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x6E201C00 | (m << 16) | (n << 5) | d)

    def movi_2d_zero(self, d: int) -> None:
        _chk_v(d)
        self.emit(0x6F00E400 | d)

    def sub_2d(self, d: int, n: int, m: int) -> None:
        _chk_v(d); _chk_v(n); _chk_v(m)
        self.emit(0x6EE08400 | (m << 16) | (n << 5) | d)

    def dup_2d_elem0(self, d: int, n: int) -> None:
        _chk_v(d); _chk_v(n)
        self.emit(0x4E080400 | (n << 5) | d)

    def dup_2d_x(self, d: int, xn: int) -> None:
        _chk_v(d); _chk_gp(xn)
        self.emit(0x4E080C00 | (xn << 5) | d)

    def umov_x_d(self, xd: int, vn: int, lane: int) -> None:
        _chk_gp(xd); _chk_v(vn)
        assert lane in (0, 1)
        imm5 = 0x08 if lane == 0 else 0x18
        self.emit(0x4E003C00 | (imm5 << 16) | (vn << 5) | xd)

    # --- Branches, calls, ADR, syscalls, timers ---
    def b(self, lbl: str) -> None:
        self.fixups.append((self.pc(), lbl, "b"))
        self.emit(0x14000000)

    def bl(self, lbl: str) -> None:
        self.fixups.append((self.pc(), lbl, "bl"))
        self.emit(0x94000000)

    def b_cond(self, cond: str, lbl: str) -> None:
        self.fixups.append((self.pc(), lbl, f"bc:{cond}"))
        self.emit(0x54000000 | COND[cond])

    def cbz(self, rt: int, lbl: str) -> None:
        _chk_gp(rt)
        self.fixups.append((self.pc(), lbl, "cbz"))
        self.emit(0xB4000000 | rt)

    def cbnz(self, rt: int, lbl: str) -> None:
        _chk_gp(rt)
        self.fixups.append((self.pc(), lbl, "cbnz"))
        self.emit(0xB5000000 | rt)

    def adr(self, rd: int, lbl: str) -> None:
        _chk_gp(rd)
        self.fixups.append((self.pc(), lbl, "adr"))
        self.emit(0x10000000 | rd)

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def svc80(self) -> None:
        self.emit(0xD4001001)

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def mrs_cntfrq(self, rt: int) -> None:
        _chk_gp(rt)
        self.emit(0xD53BE000 | rt)

    def mrs_cntvct(self, rt: int) -> None:
        _chk_gp(rt)
        self.emit(0xD53BE040 | rt)

    def resolve(self) -> bytes:
        for pos, lbl, kind in self.fixups:
            if lbl not in self.labels:
                raise ValueError(f"Undefined label: {lbl}")
            delta = self.labels[lbl] - pos
            word = struct.unpack_from("<I", self.code, pos)[0]
            if kind in ("b", "bl"):
                assert delta % 4 == 0 and -(1 << 27) <= delta < (1 << 27)
                word |= (delta // 4) & 0x03FFFFFF
            elif kind.startswith("bc:") or kind in ("cbz", "cbnz"):
                assert delta % 4 == 0 and -(1 << 20) <= delta < (1 << 20), f"Branch out of range: {lbl} ({delta})"
                word |= ((delta // 4) & 0x7FFFF) << 5
            elif kind == "adr":
                assert -(1 << 20) <= delta < (1 << 20), f"ADR out of range: {lbl} ({delta})"
                immlo = delta & 0x3
                immhi = (delta >> 2) & 0x7FFFF
                word |= (immlo << 29) | (immhi << 5)
            else:
                raise ValueError(f"Unknown fixup kind: {kind}")
            struct.pack_into("<I", self.code, pos, word)
        return bytes(self.code)


def emit_syscall_exit(a: A64, code: int) -> None:
    a.movz(0, code)
    a.movz(16, SYS_EXIT)
    a.svc80()


def emit_program() -> bytes:
    a = A64()

    # =========================================================================
    # _start(x0=argc, x1=argv)
    # =========================================================================
    a.label("_start")
    a.sub_sp(CTX_SIZE)
    a.mov_from_sp(19)  # x19 = &Ctx

    # Check argc == 3
    a.cmp_imm(0, 3)
    a.b_cond("ne", "fail_argc")

    # Save argv[1], argv[2]
    a.ldr(2, 1, 8)
    a.ldr(3, 1, 16)
    a.str_(2, 19, CTX["argv1"])
    a.str_(3, 19, CTX["argv2"])

    # Live CNTFRQ_EL0 + t_total_start
    a.mrs_cntfrq(0)
    a.str_(0, 19, CTX["freq"])
    a.isb()
    a.mrs_cntvct(0)
    a.str_(0, 19, CTX["t_total_start"])

    # open(argv[1], O_RDONLY, 0)
    a.ldr(0, 19, CTX["argv1"])
    a.movz(1, O_RDONLY)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc80()
    a.b_cond("cs", "fail_open_in")
    a.str_(0, 19, CTX["in_fd"])

    # fstat64(in_fd, &ctx.stat_tmp)
    a.add_imm(1, 19, CTX["stat_tmp"])
    a.movz(16, SYS_FSTAT64)
    a.svc80()
    a.b_cond("cs", "fail_fstat_in")

    # Check S_ISREG(st_mode) at offset 4 (uint16_t)
    a.ldr_h(0, 19, CTX["stat_tmp"] + 4)
    a.movz(1, S_IFMT)
    a.and_r(0, 0, 1)
    a.movz(1, S_IFREG)
    a.cmp(0, 1)
    a.b_cond("ne", "fail_in_io")

    # Save in_st.st_dev (int32 @ 0), st_ino (u64 @ 8), st_size (i64 @ 96)
    a.ldr_w(0, 19, CTX["stat_tmp"] + 0)
    a.str_(0, 19, CTX["in_st_dev"])
    a.ldr(1, 19, CTX["stat_tmp"] + 8)
    a.str_(1, 19, CTX["in_st_ino"])
    a.ldr(2, 19, CTX["stat_tmp"] + 96)
    a.str_(2, 19, CTX["in_st_size"])
    a.cmp_imm(2, 64)
    a.b_cond("lt", "fail_fstat_in")

    # read_exact(in_fd, &ctx.stat_tmp, 64) -> InHeader (0=ok, 1=eof, 2=ioerr)
    a.ldr(0, 19, CTX["in_fd"])
    a.add_imm(1, 19, CTX["stat_tmp"])
    a.movz(2, 64)
    a.bl("read_exact")
    a.cmp_imm(0, 1)
    a.b_cond("eq", "fail_fstat_in")
    a.cmp_imm(0, 2)
    a.b_cond("eq", "fail_in_io")

    # Validate InHeader
    a.add_imm(20, 19, CTX["stat_tmp"])
    a.ldr_w(0, 20, 0)  # magic
    a.mov_imm64(1, MAGIC_IN)
    a.cmp(0, 1)
    a.b_cond("ne", "fail_header")

    a.ldr_w(0, 20, 4)  # version
    a.cmp_imm(0, 1)
    a.b_cond("ne", "fail_header")

    a.ldr(0, 20, 56)  # flags
    a.cbnz(0, "fail_header")

    a.ldr_w(1, 20, 8)   # Z
    a.cmp_imm(1, 2)
    a.b_cond("lo", "fail_header")
    a.cmp_imm(1, 64)
    a.b_cond("hi", "fail_header")

    a.ldr_w(2, 20, 12)  # T
    a.cmp_imm(2, 24)
    a.b_cond("lo", "fail_header")
    a.mov_imm64(3, 100000)
    a.cmp(2, 3)
    a.b_cond("hi", "fail_header")

    a.ldr_w(4, 20, 16)  # B
    a.mov_imm64(5, 10000)
    a.cmp(4, 5)
    a.b_cond("hi", "fail_header")

    a.ldr_w(6, 20, 20)  # L
    a.cmp_imm(6, 1)
    a.b_cond("lo", "fail_header")
    a.cmp(6, 2)
    a.b_cond("hi", "fail_header")

    # Validate t1, t2, eps are finite; eps > 0; t1 <= t2
    a.mov_imm64(7, 0x7FF0000000000000)
    for off in (32, 40, 48):
        a.ldr(8, 20, off)
        a.and_r(9, 8, 7)
        a.cmp(9, 7)
        a.b_cond("eq", "fail_header")
    a.ldr_d(0, 20, 32)  # t1
    a.ldr_d(1, 20, 40)  # t2
    a.ldr_d(2, 20, 48)  # eps
    a.fcmp_d_zero(2)
    a.b_cond("le", "fail_header")
    a.fcmp_d(0, 1)
    a.b_cond("gt", "fail_header")

    # Store validated header parameters into Ctx
    a.str_(1, 19, CTX["Z"])
    a.str_(2, 19, CTX["T"])
    a.str_(4, 19, CTX["B"])
    a.str_(6, 19, CTX["L"])
    a.ldr(8, 20, 24)
    a.str_(8, 19, CTX["seed"])
    a.str_d(0, 19, CTX["t1"])
    a.str_d(1, 19, CTX["t2"])
    a.str_d(2, 19, CTX["eps"])

    # expected_in = 64 + (5*Z*T + T) * 8
    a.mul(8, 1, 2)       # ZT
    a.movz(9, 5)
    a.mul(9, 9, 8)       # 5*ZT
    a.add(9, 9, 2)       # 5*ZT + T
    a.lsl_imm(9, 9, 3)   # *8
    a.add_imm(9, 9, 64)
    a.str_(9, 19, CTX["expected_in"])
    a.ldr(10, 19, CTX["in_st_size"])
    a.cmp(10, 9)
    a.b_cond("ne", "fail_size")

    # Private anonymous copy via read() loop: eliminates TOCTOU & SIGBUS
    a.mov_imm64(7, 16383)
    a.add(10, 9, 7)
    a.mov_imm64(8, ~16383)
    a.and_r(10, 10, 8)
    a.str_(10, 19, CTX["in_alloc"])

    a.movz(0, 0)
    a.mov(1, 10)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIV_ANON)
    a.movn(4, 0)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc80()
    a.b_cond("cs", "fail_in_io")
    a.str_(0, 19, CTX["in_map"])

    # Copy 64-byte header from &ctx.stat_tmp into in_map[0..63]
    a.add_imm(1, 19, CTX["stat_tmp"])
    a.ldp_q(0, 1, 1, 0)
    a.ldp_q(2, 3, 1, 32)
    a.str_q(0, 0, 0)
    a.str_q(1, 0, 16)
    a.str_q(2, 0, 32)
    a.str_q(3, 0, 48)

    # read_exact(in_fd, in_map + 64, expected_in - 64)
    a.ldr(0, 19, CTX["in_fd"])
    a.ldr(1, 19, CTX["in_map"]); a.add_imm(1, 1, 64)
    a.ldr(2, 19, CTX["expected_in"]); a.sub_imm(2, 2, 64)
    a.bl("read_exact")
    a.cmp_imm(0, 1)
    a.b_cond("eq", "fail_size")
    a.cmp_imm(0, 2)
    a.b_cond("eq", "fail_in_io")

    # Probe 1 extra byte to catch concurrent file growth
    a.label("probe_eof_retry")
    a.ldr(0, 19, CTX["in_fd"])
    a.add_imm(1, 19, CTX["stat_tmp"])
    a.movz(2, 1)
    a.movz(16, SYS_READ)
    a.svc80()
    a.b_cond("cc", "probe_eof_ok")
    a.cmp_imm(0, EINTR)
    a.b_cond("eq", "probe_eof_retry")
    a.b("fail_in_io")
    a.label("probe_eof_ok")
    a.cbnz(0, "fail_size")

    # Set input array pointers into private anonymous buffer
    a.ldr(20, 19, CTX["in_map"])
    a.add_imm(20, 20, 64)
    a.ldr(1, 19, CTX["Z"])
    a.ldr(2, 19, CTX["T"])
    a.mul(21, 1, 2)             # ZT
    a.lsl_imm(22, 21, 3)        # ZT * 8
    a.str_(20, 19, CTX["lbmp"])
    a.add(20, 20, 22); a.str_(20, 19, CTX["mcl"])
    a.add(20, 20, 22); a.str_(20, 19, CTX["cong"])
    a.add(20, 20, 22); a.str_(20, 19, CTX["load"])
    a.add(20, 20, 22); a.str_(20, 19, CTX["solar"])
    a.add(20, 20, 22); a.str_(20, 19, CTX["wind"])

    # Strict input finiteness (3*ZT) + finiteness & non-negativity (2*ZT + T)
    a.ldr(0, 19, CTX["lbmp"])
    a.movz(1, 3)
    a.mul(1, 1, 21)
    a.movz(2, 0)
    a.bl("validate_finite_neon")
    a.cbz(0, "fail_nonfinite")

    a.ldr(0, 19, CTX["load"])
    a.lsl_imm(1, 21, 1)
    a.ldr(2, 19, CTX["T"])
    a.add(1, 1, 2)
    a.movz(2, 1)
    a.bl("validate_finite_neon")
    a.cbz(0, "fail_nonfinite")

    # open(argv[2], O_RDWR | O_CREAT, 0644) -- NO O_TRUNC!
    a.ldr(0, 19, CTX["argv2"])
    a.movz(1, O_RDWR_CREAT)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc80()
    a.b_cond("cs", "fail_open_out")
    a.str_(0, 19, CTX["out_fd"])

    # fstat64(out_fd, &ctx.stat_tmp) & check (st_dev, st_ino) BEFORE any ftruncate!
    a.add_imm(1, 19, CTX["stat_tmp"])
    a.movz(16, SYS_FSTAT64)
    a.svc80()
    a.b_cond("cs", "fail_alias")
    a.ldr_w(0, 19, CTX["stat_tmp"] + 0)
    a.ldr(1, 19, CTX["in_st_dev"])
    a.cmp(0, 1)
    a.b_cond("ne", "alias_ok")
    a.ldr(2, 19, CTX["stat_tmp"] + 8)
    a.ldr(3, 19, CTX["in_st_ino"])
    a.cmp(2, 3)
    a.b_cond("eq", "fail_alias")
    a.label("alias_ok")

    # Check S_ISREG(out_st.st_mode) before closing/staging
    a.ldr_h(0, 19, CTX["stat_tmp"] + 4)
    a.movz(1, S_IFMT)
    a.and_r(0, 0, 1)
    a.movz(1, S_IFREG)
    a.cmp(0, 1)
    a.b_cond("ne", "fail_out_io")

    # Close in_fd now (private copy already validated) and check return code
    a.ldr(0, 19, CTX["in_fd"])
    a.movz(16, SYS_CLOSE)
    a.svc80()
    a.b_cond("cs", "fail_out_io")

    # Compute P, r168_len, r720_len, M, K, out_bytes, out_alloc
    a.ldr(1, 19, CTX["Z"])
    a.sub_imm(2, 1, 1)
    a.mul(3, 1, 2)
    a.lsr_imm(3, 3, 1)  # P = Z*(Z-1)/2
    a.str_(3, 19, CTX["P"])

    a.ldr(4, 19, CTX["T"])
    a.movz(5, 0)
    a.cmp_imm(4, 168)
    a.b_cond("lo", "skip_r168_len")
    a.sub_imm(5, 4, 167)
    a.label("skip_r168_len")
    a.str_(5, 19, CTX["r168_len"])

    a.movz(6, 0)
    a.cmp_imm(4, 720)
    a.b_cond("lo", "skip_r720_len")
    a.sub_imm(6, 4, 719)
    a.label("skip_r720_len")
    a.str_(6, 19, CTX["r720_len"])

    a.ldr(7, 19, CTX["L"])
    a.sub(8, 4, 7)
    a.add_imm(8, 8, 1)
    a.str_(8, 19, CTX["M"])
    a.udiv(9, 4, 7)
    a.str_(9, 19, CTX["K"])

    # out_bytes = 64 + Z*256 + P*160 + P*(r168_len + r720_len)*8
    a.lsl_imm(10, 1, 8)
    a.add_imm(10, 10, 64)
    a.movz(11, 160)
    a.mul(11, 3, 11)
    a.add(10, 10, 11)
    a.add(12, 5, 6)
    a.mul(12, 3, 12)
    a.lsl_imm(12, 12, 3)
    a.add(10, 10, 12)
    a.str_(10, 19, CTX["out_bytes"])

    a.mov_imm64(7, 16383)
    a.add(11, 10, 7)
    a.mov_imm64(8, ~16383)
    a.and_r(11, 11, 8)
    a.str_(11, 19, CTX["out_alloc"])

    # Allocate anonymous out_stage (defer ftruncate(out_fd) until AFTER output finiteness passes)
    a.movz(0, 0)
    a.mov(1, 11)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIV_ANON)
    a.movn(4, 0)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc80()
    a.b_cond("cs", "fail_out_io")
    a.str_(0, 19, CTX["out_stage"])

    # Output section pointers inside out_stage
    a.add_imm(20, 0, 64)
    a.str_(20, 19, CTX["zstats"])
    a.ldr(1, 19, CTX["Z"])
    a.lsl_imm(1, 1, 8)
    a.add(20, 20, 1)
    a.str_(20, 19, CTX["pstats"])
    a.ldr(2, 19, CTX["P"])
    a.movz(3, 160)
    a.mul(3, 2, 3)
    a.add(20, 20, 3)
    a.str_(20, 19, CTX["roll168_all"])
    a.ldr(4, 19, CTX["r168_len"])
    a.mul(4, 2, 4)
    a.lsl_imm(4, 4, 3)
    a.add(20, 20, 4)
    a.str_(20, 19, CTX["roll720_all"])

    # Scratch anonymous mmap
    a.ldr(20, 19, CTX["T"])
    a.ldr(1, 19, CTX["B"])
    a.cmp(1, 20)
    a.csel(20, 1, 20, "hi")
    a.movz(2, 16)
    a.cmp(2, 20)
    a.csel(20, 2, 20, "hi")  # x20 = sort_cap

    # scratch_elems = sort_cap + T + (T+1) + 4*Z*M + M + K + 3*Z*B + 2*Z + 64
    a.ldr(1, 19, CTX["T"])
    a.ldr(2, 19, CTX["Z"])
    a.ldr(3, 19, CTX["M"])
    a.ldr(4, 19, CTX["K"])
    a.ldr(5, 19, CTX["B"])
    a.mov(6, 20)
    a.add(6, 6, 1)
    a.add(6, 6, 1)
    a.add_imm(6, 6, 1)
    a.mul(7, 2, 3)
    a.add(6, 6, 7, lsl=2)
    a.add(6, 6, 3)
    a.add(6, 6, 4)
    a.mul(8, 2, 5)
    a.movz(9, 3)
    a.mul(8, 8, 9)
    a.add(6, 6, 8)
    a.add(6, 6, 2, lsl=1)   # + 2*Z for valid_s_cnt / valid_w_cnt
    a.add_imm(6, 6, 64)
    a.lsl_imm(6, 6, 3)
    a.mov_imm64(7, 16383)
    a.add(6, 6, 7)
    a.mov_imm64(8, ~16383)
    a.and_r(6, 6, 8)
    a.str_(6, 19, CTX["scratch_bytes"])

    a.movz(0, 0)
    a.mov(1, 6)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIV_ANON)
    a.movn(4, 0)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc80()
    a.b_cond("cs", "fail_out_io")
    a.str_(0, 19, CTX["scratch"])

    # Carve scratch pointers
    a.mov(21, 0)
    a.ldr(1, 19, CTX["T"])
    a.ldr(2, 19, CTX["Z"])
    a.ldr(3, 19, CTX["M"])
    a.ldr(4, 19, CTX["K"])
    a.ldr(5, 19, CTX["B"])
    a.mul(7, 2, 3)
    a.mul(8, 2, 5)

    a.str_(21, 19, CTX["sort_buf"]);     a.add(21, 21, 20, lsl=3)
    a.str_(21, 19, CTX["spread_buf"]);   a.add(21, 21, 1, lsl=3)
    a.str_(21, 19, CTX["pref_buf"]);     a.add(21, 21, 1, lsl=3); a.add_imm(21, 21, 8)
    a.str_(21, 19, CTX["blk_P"]);        a.add(21, 21, 7, lsl=3)
    a.str_(21, 19, CTX["blk_S"]);        a.add(21, 21, 7, lsl=3)
    a.str_(21, 19, CTX["blk_SP"]);       a.add(21, 21, 7, lsl=3)
    a.str_(21, 19, CTX["blk_WP"]);       a.add(21, 21, 7, lsl=3)
    a.str_(21, 19, CTX["blk_W"]);        a.add(21, 21, 3, lsl=3)
    a.str_(21, 19, CTX["boot_idx"]);     a.add(21, 21, 4, lsl=3)
    a.str_(21, 19, CTX["boot_mean_P"]);  a.add(21, 21, 8, lsl=3)
    a.str_(21, 19, CTX["boot_solar_cr"]);a.add(21, 21, 8, lsl=3)
    a.str_(21, 19, CTX["boot_wind_cr"]); a.add(21, 21, 8, lsl=3)
    a.str_(21, 19, CTX["valid_s_cnt"]);  a.add(21, 21, 2, lsl=3)
    a.str_(21, 19, CTX["valid_w_cnt"])

    # Pre-touch out_stage & scratch pages identically before compute timer
    a.ldr(0, 19, CTX["out_stage"])
    a.ldr(1, 19, CTX["out_alloc"])
    a.bl("pretouch_pages")
    a.ldr(0, 19, CTX["scratch"])
    a.ldr(1, 19, CTX["scratch_bytes"])
    a.bl("pretouch_pages")

    # Precompute inv_T and inv_Tm1 identically before compute timer
    a.adr(20, "const_doubles")
    a.ldr_d(0, 20, C_OFF["1.0"])
    a.ldr(1, 19, CTX["T"])
    a.ucvtf_d(1, 1)
    a.fdiv_d(2, 0, 1)
    a.str_d(2, 19, CTX["inv_T"])
    a.sub_imm(1, 1, 1)
    a.ucvtf_d(1, 1)
    a.fdiv_d(2, 0, 1)
    a.str_d(2, 19, CTX["inv_Tm1"])

    # === START PURE COMPUTE TIMER ===
    a.isb()
    a.mrs_cntvct(0)
    a.str_(0, 19, CTX["t_comp_start"])

    a.bl("run_zonal_engine")
    a.ldr(0, 19, CTX["B"])
    a.cbz(0, "skip_bootstrap")
    a.bl("run_bootstrap_engine")
    a.label("skip_bootstrap")
    a.bl("run_pairs_engine")

    # === STOP COMPUTE TIMER ===
    a.isb()
    a.mrs_cntvct(0)
    a.str_(0, 19, CTX["t_comp_end"])

    # === POST-COMPUTE IEEE-754 0x7FF OUTPUT FINITENESS GUARD (BEFORE ftruncate) ===
    a.bl("validate_outputs_neon")
    a.cbz(0, "fail_out_nonfinite")

    # Deferred ftruncate(out_fd, out_bytes) AFTER all validation & output finiteness succeed
    a.ldr(0, 19, CTX["out_fd"])
    a.ldr(1, 19, CTX["out_bytes"])
    a.movz(16, SYS_FTRUNCATE)
    a.svc80()
    a.b_cond("cs", "fail_out_io")

    # mmap output file
    a.movz(0, 0)
    a.ldr(1, 19, CTX["out_bytes"])
    a.movz(2, PROT_RW)
    a.movz(3, MAP_SHARED)
    a.ldr(4, 19, CTX["out_fd"])
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc80()
    a.b_cond("cs", "fail_out_io")
    a.str_(0, 19, CTX["out_map"])

    # Write OutHeader into out_stage
    a.ldr(22, 19, CTX["out_stage"])
    a.mov_imm64(0, MAGIC_OUT)
    a.str_w(0, 22, 0)
    a.movz(0, 1)
    a.str_w(0, 22, 4)
    a.ldr(0, 19, CTX["Z"]);        a.str_w(0, 22, 8)
    a.ldr(0, 19, CTX["T"]);        a.str_w(0, 22, 12)
    a.ldr(0, 19, CTX["P"]);        a.str_w(0, 22, 16)
    a.ldr(0, 19, CTX["B"]);        a.str_w(0, 22, 20)
    a.ldr(0, 19, CTX["r168_len"]); a.str_w(0, 22, 24)
    a.ldr(0, 19, CTX["r720_len"]); a.str_w(0, 22, 28)
    a.ldr(0, 19, CTX["freq"]);     a.str_(0, 22, 32)
    a.ldr(0, 19, CTX["t_comp_end"])
    a.ldr(1, 19, CTX["t_comp_start"])
    a.sub(0, 0, 1)
    a.str_(0, 22, 40)
    a.movz(0, 3)  # raw ARM64 + NEON kernel_flags = 3
    a.str_(0, 22, 56)

    # Copy staged output to out_map via NEON (out_bytes is always multiple of 8)
    a.ldr(0, 19, CTX["out_stage"])
    a.ldr(1, 19, CTX["out_map"])
    a.ldr(2, 19, CTX["out_bytes"])
    a.lsr_imm(2, 2, 3)  # count in doubles
    a.bl("copy_f64_neon")

    # Stamp total_ticks right after copy
    a.isb()
    a.mrs_cntvct(0)
    a.ldr(1, 19, CTX["t_total_start"])
    a.sub(0, 0, 1)
    a.ldr(22, 19, CTX["out_map"])
    a.str_(0, 22, 48)

    # Checked cleanup: verify EVERY munmap & close return status (carry flag)
    a.movz(28, 0)  # rc_clean = 0
    a.movz(27, 10)
    for ptr_k, sz_k in [
        ("scratch", "scratch_bytes"),
        ("out_stage", "out_alloc"),
        ("out_map", "out_bytes"),
    ]:
        a.ldr(0, 19, CTX[ptr_k]); a.ldr(1, 19, CTX[sz_k]); a.movz(16, SYS_MUNMAP); a.svc80()
        a.csel(28, 27, 28, "cs")
    a.ldr(0, 19, CTX["out_fd"]); a.movz(16, SYS_CLOSE); a.svc80()
    a.csel(28, 27, 28, "cs")
    a.ldr(0, 19, CTX["in_map"]); a.ldr(1, 19, CTX["in_alloc"]); a.movz(16, SYS_MUNMAP); a.svc80()
    a.csel(28, 27, 28, "cs")

    a.mov(0, 28)
    a.movz(16, SYS_EXIT)
    a.svc80()

    # Error exit stubs (deterministic codes 1..11)
    for lbl, code in [
        ("fail_argc", 1),
        ("fail_open_in", 2),
        ("fail_fstat_in", 3),
        ("fail_header", 4),
        ("fail_size", 5),
        ("fail_in_io", 6),
        ("fail_nonfinite", 7),
        ("fail_open_out", 8),
        ("fail_alias", 9),
        ("fail_out_io", 10),
        ("fail_out_nonfinite", 11),
    ]:
        a.label(lbl)
        emit_syscall_exit(a, code)

    # =========================================================================
    # read_exact(x0=fd, x1=buf, x2=len) -> x0 (0=ok, 1=eof, 2=ioerr)
    # =========================================================================
    a.label("read_exact")
    a.mov(10, 0)  # fd
    a.mov(11, 1)  # buf
    a.mov(12, 2)  # rem
    a.label("re_loop")
    a.cbz(12, "re_ok")
    a.mov(0, 10)
    a.mov(1, 11)
    a.mov(2, 12)
    a.movz(16, SYS_READ)
    a.svc80()
    a.b_cond("cc", "re_got")
    a.cmp_imm(0, EINTR)
    a.b_cond("eq", "re_loop")
    a.movz(0, 2)
    a.ret()
    a.label("re_got")
    a.cbz(0, "re_eof")
    a.add(11, 11, 0)
    a.sub(12, 12, 0)
    a.b("re_loop")
    a.label("re_ok")
    a.movz(0, 0)
    a.ret()
    a.label("re_eof")
    a.movz(0, 1)
    a.ret()

    # =========================================================================
    # pretouch_pages(x0=buf, x1=bytes) -- touches every 16KB page with zero
    # =========================================================================
    a.label("pretouch_pages")
    a.movz(2, 0)
    a.movz(3, 16384)
    a.cbz(1, "pt_done")
    a.label("pt_loop")
    a.str_(2, 0, 0)
    a.add(0, 0, 3)
    a.sub(1, 1, 3)
    a.cbnz(1, "pt_loop")
    a.label("pt_done")
    a.ret()

    # =========================================================================
    # validate_finite_neon(x0=ptr, x1=n, x2=req_nonneg) -> x0 (1=ok, 0=bad)
    # Rejects NaN, +Inf, -Inf (exponent mask 0x7FF), and <0.0 if req_nonneg!=0
    # =========================================================================
    a.label("validate_finite_neon")
    a.mov_imm64(3, 0x7FF0000000000000)
    a.dup_2d_x(2, 3)         # v2 = mask
    a.movi_2d_zero(3)        # v3 = bad_accum = 0
    a.lsr_imm(4, 1, 1)       # pairs = n // 2
    a.cbz(4, "vf_tail")
    a.cbnz(2, "vf_loop_nn")

    a.label("vf_loop_fin")
    a.ldr_q_post(0, 0, 16)
    a.and_16b(1, 0, 2)
    a.cmeq_2d(1, 1, 2)
    a.orr_16b(3, 3, 1)
    a.subs_imm(4, 4, 1)
    a.b_cond("ne", "vf_loop_fin")
    a.b("vf_check_vec")

    a.label("vf_loop_nn")
    a.ldr_q_post(0, 0, 16)
    a.and_16b(1, 0, 2)
    a.cmeq_2d(1, 1, 2)
    a.fcmlt_2d_zero(4, 0)
    a.orr_16b(1, 1, 4)
    a.orr_16b(3, 3, 1)
    a.subs_imm(4, 4, 1)
    a.b_cond("ne", "vf_loop_nn")

    a.label("vf_check_vec")
    a.umov_x_d(5, 3, 0)
    a.umov_x_d(6, 3, 1)
    a.orr_r(5, 5, 6)
    a.cbnz(5, "vf_fail")

    a.label("vf_tail")
    a.movz(5, 1)
    a.and_r(5, 1, 5)
    a.cbz(5, "vf_ok")
    a.ldr(6, 0, 0)
    a.and_r(7, 6, 3)
    a.cmp(7, 3)
    a.b_cond("eq", "vf_fail")
    a.cbz(2, "vf_ok")
    a.fmov_d_from_x(0, 6)
    a.fcmp_d_zero(0)
    a.b_cond("lt", "vf_fail")

    a.label("vf_ok")
    a.movz(0, 1)
    a.ret()
    a.label("vf_fail")
    a.movz(0, 0)
    a.ret()

    # =========================================================================
    # validate_outputs_neon(x19=&Ctx) -> x0 (1=all finite, 0=any NaN/Inf)
    # Scans ALL ZoneStats doubles (27 + total_load_mwh), ALL PairStats doubles
    # (18 per pair), and ALL roll168 + roll720 trajectories.
    # =========================================================================
    a.label("validate_outputs_neon")
    a.stp_pre_sp(29, 30, -48)
    a.stp_sp(20, 21, 16)
    a.stp_sp(22, 23, 32)

    # 1. Scan all Z ZoneStats
    a.ldr(20, 19, CTX["zstats"])
    a.ldr(21, 19, CTX["Z"])
    a.mov_imm64(22, 0x7FF0000000000000)
    a.label("vo_z_loop")
    a.cbz(21, "vo_pairs_init")
    a.mov(0, 20)
    a.movz(1, 27)
    a.movz(2, 0)
    a.bl("validate_finite_neon")
    a.cbz(0, "vo_fail")
    # Check total_load_mwh at +0xF8
    a.ldr(0, 20, 0xF8)
    a.and_r(1, 0, 22)
    a.cmp(1, 22)
    a.b_cond("eq", "vo_fail")
    a.add_imm(20, 20, 256)
    a.sub_imm(21, 21, 1)
    a.b("vo_z_loop")

    # 2. Scan all P PairStats (18 doubles starting at +0x10)
    a.label("vo_pairs_init")
    a.ldr(20, 19, CTX["pstats"])
    a.ldr(21, 19, CTX["P"])
    a.label("vo_p_loop")
    a.cbz(21, "vo_roll_check")
    a.add_imm(0, 20, 16)
    a.movz(1, 18)
    a.movz(2, 0)
    a.bl("validate_finite_neon")
    a.cbz(0, "vo_fail")
    a.add_imm(20, 20, 160)
    a.sub_imm(21, 21, 1)
    a.b("vo_p_loop")

    # 3. Scan contiguous roll168_all + roll720_all
    a.label("vo_roll_check")
    a.ldr(0, 19, CTX["roll168_all"])
    a.ldr(1, 19, CTX["r168_len"])
    a.ldr(2, 19, CTX["r720_len"])
    a.add(1, 1, 2)
    a.ldr(3, 19, CTX["P"])
    a.mul(1, 1, 3)
    a.cbz(1, "vo_ok")
    a.movz(2, 0)
    a.bl("validate_finite_neon")
    a.cbz(0, "vo_fail")

    a.label("vo_ok")
    a.movz(0, 1)
    a.b("vo_ret")
    a.label("vo_fail")
    a.movz(0, 0)
    a.label("vo_ret")
    a.ldp_sp(22, 23, 32)
    a.ldp_sp(20, 21, 16)
    a.ldp_post_sp(29, 30, 48)
    a.ret()

    # =========================================================================
    # heapsort_f64(x0=arr, x1=n) -- hole-sift + fcsel/csel child selection
    # =========================================================================
    a.label("heapsort_f64")
    a.cmp_imm(1, 2)
    a.b_cond("lo", "hs_done")
    a.lsr_imm(2, 1, 1)  # start = n // 2

    # Heapify phase (bottom-tested single back-edge + parallel left/right child addr)
    a.label("hs_build_loop")
    a.sub_imm(2, 2, 1)
    a.mov(3, 2)             # root = start
    a.ldr_d_idx8(2, 0, 3)   # d2 = val = a[start]
    a.lsl_imm(6, 3, 1)      # 2*root
    a.add_imm(4, 6, 1)      # left = 2*root + 1
    a.cmp(4, 1)
    a.b_cond("hs", "hs_sift1_end")
    a.label("hs_sift1")
    a.add_imm(5, 6, 2)      # right = 2*root + 2
    a.ldr_d_idx8(0, 0, 4)   # d0 = a[left]
    a.cmp(5, 1)
    a.b_cond("hs", "hs_sift1_chk")
    a.ldr_d_idx8(1, 0, 5)   # d1 = a[right]
    a.fcmp_d(0, 1)
    a.csel(4, 5, 4, "lt")
    a.fcsel_d(0, 1, 0, "lt")
    a.label("hs_sift1_chk")
    a.fcmp_d(2, 0)
    a.b_cond("ge", "hs_sift1_end")
    a.str_d_idx8(0, 0, 3)
    a.mov(3, 4)
    a.lsl_imm(6, 4, 1)
    a.add_imm(4, 6, 1)
    a.cmp(4, 1)
    a.b_cond("lo", "hs_sift1")
    a.label("hs_sift1_end")
    a.str_d_idx8(2, 0, 3)
    a.cbnz(2, "hs_build_loop")

    # Extraction phase (bottom-tested single back-edge + parallel left/right child addr)
    a.sub_imm(2, 1, 1)      # end = n - 1
    a.label("hs_ext_loop")
    a.ldr_d(0, 0, 0)        # a[0] (max)
    a.ldr_d_idx8(2, 0, 2)   # d2 = val = a[end]
    a.str_d_idx8(0, 0, 2)   # a[end] = max
    a.movz(3, 0)            # root = 0
    a.movz(6, 0)            # 2*root = 0
    a.movz(4, 1)            # left = 1
    a.cmp_imm(2, 1)
    a.b_cond("ls", "hs_sift2_end")
    a.label("hs_sift2")
    a.add_imm(5, 6, 2)      # right = 2*root + 2
    a.ldr_d_idx8(0, 0, 4)
    a.cmp(5, 2)
    a.b_cond("hs", "hs_sift2_chk")
    a.ldr_d_idx8(1, 0, 5)
    a.fcmp_d(0, 1)
    a.csel(4, 5, 4, "lt")
    a.fcsel_d(0, 1, 0, "lt")
    a.label("hs_sift2_chk")
    a.fcmp_d(2, 0)
    a.b_cond("ge", "hs_sift2_end")
    a.str_d_idx8(0, 0, 3)
    a.mov(3, 4)
    a.lsl_imm(6, 4, 1)
    a.add_imm(4, 6, 1)
    a.cmp(4, 2)
    a.b_cond("lo", "hs_sift2")
    a.label("hs_sift2_end")
    a.str_d_idx8(2, 0, 3)
    a.subs_imm(2, 2, 1)
    a.b_cond("ne", "hs_ext_loop")

    a.label("hs_done")
    a.ret()

    # =========================================================================
    # quantile_sorted(x0=arr, x1=n, d0=q) -> d0, leaf
    # =========================================================================
    a.label("quantile_sorted")
    a.cbz(1, "qs_zero")
    a.sub_imm(2, 1, 1)
    a.ucvtf_d(1, 2)
    a.fmul_d(1, 0, 1)
    a.fcvtzu_x_d(3, 1)
    a.add_imm(4, 3, 1)
    a.cmp(4, 1)
    a.csel(4, 4, 3, "lo")
    a.ucvtf_d(2, 3)
    a.fsub_d(2, 1, 2)
    a.ldr_d_idx8(3, 0, 3)
    a.ldr_d_idx8(4, 0, 4)
    a.fsub_d(4, 4, 3)
    a.fmadd_d(0, 2, 4, 3)
    a.ret()
    a.label("qs_zero")
    a.fmov_d_zero(0)
    a.ret()

    # =========================================================================
    # run_zonal_engine(x19=&Ctx)
    # =========================================================================
    a.label("run_zonal_engine")
    a.stp_pre_sp(29, 30, -96)
    a.stp_sp(20, 21, 16)
    a.stp_sp(22, 23, 32)
    a.stp_sp(24, 25, 48)
    a.stp_sp(26, 27, 64)
    a.str_(28, 19, CTX["stat_tmp"])

    # Compute sum_W using NEON .2d
    a.ldr(0, 19, CTX["wind"])
    a.ldr(1, 19, CTX["T"])
    a.movi_2d_zero(0)
    a.lsr_imm(2, 1, 1)
    a.cbz(2, "zw_tail")
    a.label("zw_loop")
    a.ldr_q_post(1, 0, 16)
    a.fadd_2d(0, 0, 1)
    a.subs_imm(2, 2, 1)
    a.b_cond("ne", "zw_loop")
    a.label("zw_tail")
    a.faddp_d(0, 0)
    a.movz(3, 1)
    a.and_r(3, 1, 3)
    a.cbz(3, "zw_done")
    a.ldr_d(1, 0, 0)
    a.fadd_d(0, 0, 1)
    a.label("zw_done")
    a.str_d(0, 19, CTX["sum_W"])

    # Zone loop: x20 = z = 0 .. Z-1
    a.movz(20, 0)
    a.label("zone_loop")
    a.ldr(0, 19, CTX["Z"])
    a.cmp(20, 0)
    a.b_cond("hs", "zone_engine_done")

    a.ldr(21, 19, CTX["T"])
    a.mul(22, 20, 21)
    a.lsl_imm(22, 22, 3)

    a.ldr(0, 19, CTX["lbmp"]);  a.add(0, 0, 22)
    a.ldr(1, 19, CTX["mcl"]);   a.add(1, 1, 22)
    a.ldr(2, 19, CTX["cong"]);  a.add(2, 2, 22)
    a.ldr(3, 19, CTX["load"]);  a.add(3, 3, 22)
    a.ldr(4, 19, CTX["solar"]); a.add(4, 4, 22)
    a.ldr(5, 19, CTX["wind"])
    a.ldr(6, 19, CTX["sort_buf"])

    for vr in (0, 1, 2, 3, 4, 5, 6, 7, 18, 19, 20):
        a.movi_2d_zero(vr)
    a.ldr_d(16, 0, 0)
    a.dup_2d_elem0(16, 16)
    a.dup_2d_elem0(17, 16)
    a.ldr_d(21, 19, CTX["t1"]); a.dup_2d_elem0(21, 21)
    a.ldr_d(22, 19, CTX["t2"]); a.dup_2d_elem0(22, 22)

    a.lsr_imm(7, 21, 1)
    a.cbz(7, "zp1_tail")
    a.label("zp1_loop")
    a.ldr_q_post(23, 0, 16)
    a.ldr_q_post(24, 1, 16)
    a.ldr_q_post(25, 2, 16)
    a.ldr_q_post(26, 3, 16)
    a.ldr_q_post(27, 4, 16)
    a.ldr_q_post(28, 5, 16)
    a.str_q_post(23, 6, 16)
    a.fadd_2d(0, 0, 23)
    a.fadd_2d(1, 1, 24)
    a.fadd_2d(2, 2, 25)
    a.fadd_2d(3, 3, 26)
    a.fmla_2d(4, 26, 23)
    a.fadd_2d(5, 5, 27)
    a.fmla_2d(6, 27, 23)
    a.fmla_2d(7, 28, 23)
    a.fmin_2d(16, 16, 23)
    a.fmax_2d(17, 17, 23)
    a.fcmlt_2d_zero(29, 23)
    a.sub_2d(18, 18, 29)
    a.fcmgt_2d(30, 23, 21)
    a.sub_2d(19, 19, 30)
    a.fcmgt_2d(31, 23, 22)
    a.sub_2d(20, 20, 31)
    a.subs_imm(7, 7, 1)
    a.b_cond("ne", "zp1_loop")

    a.label("zp1_tail")
    for vr in (0, 1, 2, 3, 4, 5, 6, 7):
        a.faddp_d(vr, vr)
    a.fminp_d(16, 16)
    a.fmaxp_d(17, 17)
    a.umov_x_d(23, 18, 0); a.umov_x_d(8, 18, 1); a.add(23, 23, 8)
    a.umov_x_d(24, 19, 0); a.umov_x_d(8, 19, 1); a.add(24, 24, 8)
    a.umov_x_d(25, 20, 0); a.umov_x_d(8, 20, 1); a.add(25, 25, 8)

    a.movz(8, 1)
    a.and_r(8, 21, 8)
    a.cbz(8, "zp1_done")
    a.ldr_d(23, 0, 0)
    a.str_d(23, 6, 0)
    a.ldr_d(24, 1, 0); a.ldr_d(25, 2, 0); a.ldr_d(26, 3, 0); a.ldr_d(27, 4, 0); a.ldr_d(28, 5, 0)
    a.fadd_d(0, 0, 23); a.fadd_d(1, 1, 24); a.fadd_d(2, 2, 25); a.fadd_d(3, 3, 26)
    a.fmadd_d(4, 26, 23, 4); a.fadd_d(5, 5, 27); a.fmadd_d(6, 27, 23, 6); a.fmadd_d(7, 28, 23, 7)
    a.fmin_d(16, 16, 23); a.fmax_d(17, 17, 23)
    a.fcmp_d_zero(23); a.cinc(23, 23, "lt")
    a.ldr_d(21, 19, CTX["t1"]); a.fcmp_d(23, 21); a.cinc(24, 24, "gt")
    a.ldr_d(22, 19, CTX["t2"]); a.fcmp_d(23, 22); a.cinc(25, 25, "gt")

    a.label("zp1_done")
    a.ldr(26, 19, CTX["zstats"])
    a.lsl_imm(8, 20, 8)
    a.add(26, 26, 8)

    a.str_d(16, 26, 0x60)
    a.str_d(17, 26, 0x68)
    a.str_(23, 26, 0xD8)
    a.str_(24, 26, 0xE0)
    a.str_(25, 26, 0xE8)
    a.str_d(3, 26, 0xF8)

    a.movz(27, 0)
    a.ldr_d(18, 19, CTX["inv_T"])
    a.ucvtf_d(19, 21)
    a.fdiv_d(19, 0, 19)
    a.str_d(19, 26, 0x00)

    a.fcmp_d_zero(3)
    a.b_cond("gt", "z_lw_ok")
    a.fmov_d_zero(20)
    a.movz(8, 1 << 0)
    a.orr_r(27, 27, 8)
    a.b("z_lw_done")
    a.label("z_lw_ok")
    a.fdiv_d(20, 4, 3)
    a.label("z_lw_done")
    a.str_d(20, 26, 0x08)
    a.fsub_d(21, 20, 19)
    a.str_d(21, 26, 0x10)

    a.fsub_d(22, 0, 1)
    a.fsub_d(22, 22, 2)
    a.fmul_d(22, 22, 18)
    a.fmul_d(23, 2, 18)
    a.fmul_d(24, 1, 18)
    a.str_d(22, 26, 0x18)
    a.str_d(23, 26, 0x20)
    a.str_d(24, 26, 0x28)

    a.fabs_d(25, 19)
    a.ldr_d(26, 19, CTX["eps"])
    a.fcmp_d(25, 26)
    a.b_cond("ge", "z_shares_ok")
    a.fmov_d_zero(28)
    a.str_d(28, 26, 0x30)
    a.str_d(28, 26, 0x38)
    a.str_d(28, 26, 0x40)
    a.movz(8, 1 << 1)
    a.orr_r(27, 27, 8)
    a.movz(28, 0)
    a.b("z_shares_done")
    a.label("z_shares_ok")
    a.fdiv_d(28, 22, 19); a.str_d(28, 26, 0x30)
    a.fdiv_d(28, 23, 19); a.str_d(28, 26, 0x38)
    a.fdiv_d(28, 24, 19); a.str_d(28, 26, 0x40)
    a.movz(28, 1)
    a.label("z_shares_done")

    a.fcmp_d_zero(5)
    a.b_cond("gt", "z_sol_ok")
    a.fmov_d_zero(29)
    a.fmov_d_zero(30)
    a.movz(8, (1 << 2) | (1 << 4))
    a.orr_r(27, 27, 8)
    a.b("z_sol_done")
    a.label("z_sol_ok")
    a.fdiv_d(29, 6, 5)
    a.cbz(28, "z_sol_cr_bad")
    a.fdiv_d(30, 29, 19)
    a.b("z_sol_done")
    a.label("z_sol_cr_bad")
    a.fmov_d_zero(30)
    a.movz(8, 1 << 4)
    a.orr_r(27, 27, 8)
    a.label("z_sol_done")
    a.str_d(29, 26, 0x98)
    a.str_d(30, 26, 0xA0)
    a.str_d(30, 26, 0xA8)
    a.str_d(30, 26, 0xB0)

    a.ldr_d(25, 19, CTX["sum_W"])
    a.fcmp_d_zero(25)
    a.b_cond("gt", "z_wnd_ok")
    a.fmov_d_zero(29)
    a.fmov_d_zero(30)
    a.movz(8, (1 << 3) | (1 << 5))
    a.orr_r(27, 27, 8)
    a.b("z_wnd_done")
    a.label("z_wnd_ok")
    a.fdiv_d(29, 7, 25)
    a.cbz(28, "z_wnd_cr_bad")
    a.fdiv_d(30, 29, 19)
    a.b("z_wnd_done")
    a.label("z_wnd_cr_bad")
    a.fmov_d_zero(30)
    a.movz(8, 1 << 5)
    a.orr_r(27, 27, 8)
    a.label("z_wnd_done")
    a.str_d(29, 26, 0xB8)
    a.str_d(30, 26, 0xC0)
    a.str_d(30, 26, 0xC8)
    a.str_d(30, 26, 0xD0)

    # NEON Pass 2: centered moments m2, m3, m4
    a.ldr(0, 19, CTX["lbmp"]); a.add(0, 0, 22)
    a.dup_2d_elem0(20, 19)
    a.movi_2d_zero(0)
    a.movi_2d_zero(1)
    a.movi_2d_zero(2)
    a.lsr_imm(7, 21, 1)
    a.cbz(7, "zp2_tail")
    a.label("zp2_loop")
    a.ldr_q_post(3, 0, 16)
    a.fsub_2d(3, 3, 20)
    a.fmul_2d(4, 3, 3)
    a.fadd_2d(0, 0, 4)
    a.fmla_2d(1, 4, 3)
    a.fmla_2d(2, 4, 4)
    a.subs_imm(7, 7, 1)
    a.b_cond("ne", "zp2_loop")
    a.label("zp2_tail")
    a.faddp_d(0, 0)
    a.faddp_d(1, 1)
    a.faddp_d(2, 2)
    a.movz(8, 1)
    a.and_r(8, 21, 8)
    a.cbz(8, "zp2_done")
    a.ldr_d(3, 0, 0)
    a.fsub_d(3, 3, 19)
    a.fmul_d(4, 3, 3)
    a.fadd_d(0, 0, 4)
    a.fmadd_d(1, 4, 3, 1)
    a.fmadd_d(2, 4, 4, 2)
    a.label("zp2_done")

    a.ldr_d(18, 19, CTX["inv_T"])
    a.ldr_d(17, 19, CTX["inv_Tm1"])
    a.fmul_d(5, 0, 17)
    a.fsqrt_d(5, 5)
    a.str_d(5, 26, 0x48)

    a.fmul_d(6, 0, 18)
    a.fcmp_d_zero(6)
    a.b_cond("gt", "z_mom_ok")
    a.fmov_d_zero(7)
    a.str_d(7, 26, 0x50)
    a.str_d(7, 26, 0x58)
    a.movz(8, 1 << 6)
    a.orr_r(27, 27, 8)
    a.b("z_mom_done")
    a.label("z_mom_ok")
    a.fmul_d(7, 1, 18)
    a.fmul_d(8, 2, 18)
    a.fsqrt_d(9, 6)
    a.fmul_d(9, 6, 9)
    a.fdiv_d(7, 7, 9)
    a.fmul_d(10, 6, 6)
    a.fdiv_d(8, 8, 10)
    a.adr(9, "const_doubles")
    a.ldr_d(11, 9, C_OFF["3.0"])
    a.fsub_d(8, 8, 11)
    a.str_d(7, 26, 0x50)
    a.str_d(8, 26, 0x58)
    a.label("z_mom_done")

    a.str_(27, 26, 0xF0)

    a.ldr(0, 19, CTX["sort_buf"])
    a.mov(1, 21)
    a.bl("heapsort_f64")

    a.adr(23, "const_doubles")
    for cname, zoff in [("0.01", 0x70), ("0.05", 0x78), ("0.50", 0x80), ("0.95", 0x88), ("0.99", 0x90)]:
        a.ldr(0, 19, CTX["sort_buf"])
        a.mov(1, 21)
        a.ldr_d(0, 23, C_OFF[cname])
        a.bl("quantile_sorted")
        a.str_d(0, 26, zoff)

    a.add_imm(20, 20, 1)
    a.b("zone_loop")

    a.label("zone_engine_done")
    a.ldr(28, 19, CTX["stat_tmp"])
    a.ldp_sp(26, 27, 64)
    a.ldp_sp(24, 25, 48)
    a.ldp_sp(22, 23, 32)
    a.ldp_sp(20, 21, 16)
    a.ldp_post_sp(29, 30, 96)
    a.ret()

    # =========================================================================
    # prefix_and_blk(x0=src, x1=pref, x2=dst_blk, x3=T, x4=L)
    # =========================================================================
    a.label("prefix_and_blk")
    a.fmov_d_zero(0)
    a.mov(8, 1)               # pref_cur = pref
    a.str_d_post(0, 8, 8)     # pref[0] = 0.0; pref_cur = pref + 1
    a.mov(5, 3)               # cnt = T
    a.label("pb_pref_loop")
    a.ldr_d_post(1, 0, 8)
    a.fadd_d(0, 0, 1)
    a.str_d_post(0, 8, 8)
    a.subs_imm(5, 5, 1)
    a.b_cond("ne", "pb_pref_loop")

    a.sub(6, 3, 4)
    a.add_imm(6, 6, 1)        # M = T - L + 1
    a.add(7, 1, 4, lsl=3)     # pref + L
    a.mov(8, 1)               # pref
    a.lsr_imm(9, 6, 1)
    a.cbz(9, "pb_blk_tail")
    a.label("pb_blk_loop")
    a.ldr_q_post(0, 7, 16)
    a.ldr_q_post(1, 8, 16)
    a.fsub_2d(0, 0, 1)
    a.str_q_post(0, 2, 16)
    a.subs_imm(9, 9, 1)
    a.b_cond("ne", "pb_blk_loop")
    a.label("pb_blk_tail")
    a.movz(10, 1)
    a.and_r(10, 6, 10)
    a.cbz(10, "pb_done")
    a.ldr_d(0, 7, 0)
    a.ldr_d(1, 8, 0)
    a.fsub_d(0, 0, 1)
    a.str_d(0, 2, 0)
    a.label("pb_done")
    a.ret()

    # =========================================================================
    # prefix_prod_and_blk(x0=srcA, x1=srcB, x2=pref, x3=dst_blk, x4=T, x5=L)
    # =========================================================================
    a.label("prefix_prod_and_blk")
    a.fmov_d_zero(0)
    a.mov(9, 2)               # pref_cur = pref
    a.str_d_post(0, 9, 8)
    a.mov(6, 4)               # cnt = T
    a.label("ppb_pref_loop")
    a.ldr_d_post(1, 0, 8)
    a.ldr_d_post(2, 1, 8)
    a.fmadd_d(0, 1, 2, 0)
    a.str_d_post(0, 9, 8)
    a.subs_imm(6, 6, 1)
    a.b_cond("ne", "ppb_pref_loop")

    a.sub(7, 4, 5)
    a.add_imm(7, 7, 1)        # M
    a.add(8, 2, 5, lsl=3)     # pref + L
    a.mov(9, 2)               # pref
    a.lsr_imm(10, 7, 1)
    a.cbz(10, "ppb_blk_tail")
    a.label("ppb_blk_loop")
    a.ldr_q_post(0, 8, 16)
    a.ldr_q_post(1, 9, 16)
    a.fsub_2d(0, 0, 1)
    a.str_q_post(0, 3, 16)
    a.subs_imm(10, 10, 1)
    a.b_cond("ne", "ppb_blk_loop")
    a.label("ppb_blk_tail")
    a.movz(11, 1)
    a.and_r(11, 7, 11)
    a.cbz(11, "ppb_done")
    a.ldr_d(0, 8, 0)
    a.ldr_d(1, 9, 0)
    a.fsub_d(0, 0, 1)
    a.str_d(0, 3, 0)
    a.label("ppb_done")
    a.ret()

    # =========================================================================
    # run_bootstrap_engine(x19=&Ctx)
    # Excludes undefined capture-rate replicates (|mp_b|<eps or zero gen)
    # instead of injecting zeros; sets FLAG_PARTIAL_BOOT_* if 0 < n_valid < B.
    # =========================================================================
    a.label("run_bootstrap_engine")
    a.stp_pre_sp(29, 30, -96)
    a.stp_sp(20, 21, 16)
    a.stp_sp(22, 23, 32)
    a.stp_sp(24, 25, 48)
    a.stp_sp(26, 27, 64)
    a.str_(28, 19, CTX["stat_tmp"])

    # Zero valid_s_cnt[0..Z-1] and valid_w_cnt[0..Z-1]
    a.ldr(0, 19, CTX["valid_s_cnt"])
    a.ldr(1, 19, CTX["valid_w_cnt"])
    a.ldr(2, 19, CTX["Z"])
    a.movz(3, 0)
    a.label("boot_zero_cnts")
    a.sub_imm(2, 2, 1)
    a.str_idx8(3, 0, 2)
    a.str_idx8(3, 1, 2)
    a.cbnz(2, "boot_zero_cnts")

    # 1. Build blk_W
    a.ldr(0, 19, CTX["wind"])
    a.ldr(1, 19, CTX["pref_buf"])
    a.ldr(2, 19, CTX["blk_W"])
    a.ldr(3, 19, CTX["T"])
    a.ldr(4, 19, CTX["L"])
    a.bl("prefix_and_blk")

    # 2. Build blk_P, blk_S, blk_SP, blk_WP per zone
    a.movz(20, 0)
    a.label("boot_prep_z")
    a.ldr(0, 19, CTX["Z"])
    a.cmp(20, 0)
    a.b_cond("hs", "boot_sim_start")
    a.ldr(21, 19, CTX["T"])
    a.ldr(22, 19, CTX["M"])
    a.mul(23, 20, 21); a.lsl_imm(23, 23, 3)
    a.mul(24, 20, 22); a.lsl_imm(24, 24, 3)

    a.ldr(0, 19, CTX["lbmp"]); a.add(0, 0, 23)
    a.ldr(1, 19, CTX["pref_buf"])
    a.ldr(2, 19, CTX["blk_P"]); a.add(2, 2, 24)
    a.mov(3, 21); a.ldr(4, 19, CTX["L"])
    a.bl("prefix_and_blk")

    a.ldr(0, 19, CTX["solar"]); a.add(0, 0, 23)
    a.ldr(1, 19, CTX["pref_buf"])
    a.ldr(2, 19, CTX["blk_S"]); a.add(2, 2, 24)
    a.mov(3, 21); a.ldr(4, 19, CTX["L"])
    a.bl("prefix_and_blk")

    a.ldr(0, 19, CTX["solar"]); a.add(0, 0, 23)
    a.ldr(1, 19, CTX["lbmp"]);  a.add(1, 1, 23)
    a.ldr(2, 19, CTX["pref_buf"])
    a.ldr(3, 19, CTX["blk_SP"]); a.add(3, 3, 24)
    a.mov(4, 21); a.ldr(5, 19, CTX["L"])
    a.bl("prefix_prod_and_blk")

    a.ldr(0, 19, CTX["wind"])
    a.ldr(1, 19, CTX["lbmp"]); a.add(1, 1, 23)
    a.ldr(2, 19, CTX["pref_buf"])
    a.ldr(3, 19, CTX["blk_WP"]); a.add(3, 3, 24)
    a.mov(4, 21); a.ldr(5, 19, CTX["L"])
    a.bl("prefix_prod_and_blk")

    a.add_imm(20, 20, 1)
    a.b("boot_prep_z")

    # 3. Run B SplitMix64 moving-block replicates
    a.label("boot_sim_start")
    a.ldr(20, 19, CTX["seed"])
    a.ldr(21, 19, CTX["K"])
    a.ldr(22, 19, CTX["M"])
    a.ldr(23, 19, CTX["B"])
    a.ldr(24, 19, CTX["Z"])
    a.ldr(0, 19, CTX["L"])
    a.mul(0, 21, 0)
    a.ucvtf_d(0, 0)
    a.adr(1, "const_doubles")
    a.ldr_d(1, 1, C_OFF["1.0"])
    a.fdiv_d(16, 1, 0)              # d16 = inv_KL
    a.ldr_d(17, 19, CTX["eps"])     # d17 = cap_eps

    a.mov_imm64(26, 0x9E3779B97F4A7C15)
    a.mov_imm64(27, 0xBF58476D1CE4E5B9)
    a.mov_imm64(28, 0x94D049BB133111EB)

    a.movz(25, 0)
    a.label("boot_b_loop")
    a.cmp(25, 23)
    a.b_cond("hs", "boot_ci_extract")

    # Draw K block indices + sum blk_W (single bottom-tested branch)
    a.ldr(0, 19, CTX["boot_idx"])
    a.ldr(1, 19, CTX["blk_W"])
    a.fmov_d_zero(18)
    a.mov(2, 21)                  # remaining = K (>= 1 since 1 <= L <= T)
    a.label("boot_k_rng")
    a.add(20, 20, 26)
    a.mov(3, 20)
    a.lsr_imm(4, 3, 30); a.eor_r(3, 3, 4); a.mul(3, 3, 27)
    a.lsr_imm(4, 3, 27); a.eor_r(3, 3, 4); a.mul(3, 3, 28)
    a.lsr_imm(4, 3, 31); a.eor_r(3, 3, 4)
    a.udiv(5, 3, 22)
    a.msub(5, 5, 22, 3)
    a.str_(5, 0, 0)
    a.add_imm(0, 0, 8)
    a.ldr_d_idx8(0, 1, 5)
    a.fadd_d(18, 18, 0)
    a.subs_imm(2, 2, 1)
    a.b_cond("ne", "boot_k_rng")

    # Evaluate all Z zones on this shared block draw (2x unrolled gather)
    a.label("boot_z_eval")
    a.movz(2, 0)
    a.label("boot_z_loop")
    a.cmp(2, 24)
    a.b_cond("hs", "boot_b_next")
    a.mul(3, 2, 22); a.lsl_imm(3, 3, 3)
    a.ldr(4, 19, CTX["blk_P"]);  a.add(4, 4, 3)
    a.ldr(5, 19, CTX["blk_S"]);  a.add(5, 5, 3)
    a.ldr(6, 19, CTX["blk_SP"]); a.add(6, 6, 3)
    a.ldr(7, 19, CTX["blk_WP"]); a.add(7, 7, 3)
    a.ldr(8, 19, CTX["boot_idx"])

    a.fmov_d_zero(0)
    a.fmov_d_zero(1)
    a.fmov_d_zero(2)
    a.fmov_d_zero(3)
    a.lsr_imm(9, 21, 1)             # K // 2
    a.cbz(9, "boot_z_k_tail")
    a.label("boot_z_k2")
    a.ldp_x_post(10, 11, 8, 16)
    a.ldr_d_idx8(4, 4, 10); a.ldr_d_idx8(8, 4, 11)
    a.ldr_d_idx8(5, 5, 10); a.ldr_d_idx8(9, 5, 11)
    a.ldr_d_idx8(6, 6, 10); a.ldr_d_idx8(10, 6, 11)
    a.ldr_d_idx8(7, 7, 10); a.ldr_d_idx8(11, 7, 11)
    a.fadd_d(0, 0, 4); a.fadd_d(0, 0, 8)
    a.fadd_d(1, 1, 5); a.fadd_d(1, 1, 9)
    a.fadd_d(2, 2, 6); a.fadd_d(2, 2, 10)
    a.fadd_d(3, 3, 7); a.fadd_d(3, 3, 11)
    a.subs_imm(9, 9, 1)
    a.b_cond("ne", "boot_z_k2")

    a.label("boot_z_k_tail")
    a.movz(9, 1)
    a.and_r(9, 21, 9)
    a.cbz(9, "boot_z_store")
    a.ldr(10, 8, 0)
    a.ldr_d_idx8(4, 4, 10); a.fadd_d(0, 0, 4)
    a.ldr_d_idx8(5, 5, 10); a.fadd_d(1, 1, 5)
    a.ldr_d_idx8(6, 6, 10); a.fadd_d(2, 2, 6)
    a.ldr_d_idx8(7, 7, 10); a.fadd_d(3, 3, 7)

    a.label("boot_z_store")
    a.fmul_d(4, 0, 16)              # mp_b = sp_b * inv_KL
    a.mul(10, 2, 23)                # z * B
    a.add(11, 10, 25)               # z*B + b
    a.ldr(12, 19, CTX["boot_mean_P"])
    a.str_d_idx8(4, 12, 11)

    a.fabs_d(7, 4)
    a.fcmp_d(7, 17)                 # |mp_b| >= cap_eps
    a.b_cond("lt", "boot_z_next")

    a.fcmp_d_zero(1)                # ss_b > 0
    a.b_cond("le", "boot_z_chk_w")
    a.fdiv_d(5, 2, 1)
    a.fdiv_d(5, 5, 4)
    a.ldr(12, 19, CTX["valid_s_cnt"])
    a.ldr_idx8(13, 12, 2)           # cnt_s = valid_s_cnt[z]
    a.add(14, 10, 13)               # z*B + cnt_s
    a.ldr(15, 19, CTX["boot_solar_cr"])
    a.str_d_idx8(5, 15, 14)
    a.add_imm(13, 13, 1)
    a.str_idx8(13, 12, 2)

    a.label("boot_z_chk_w")
    a.fcmp_d_zero(18)               # sw_b > 0
    a.b_cond("le", "boot_z_next")
    a.fdiv_d(6, 3, 18)
    a.fdiv_d(6, 6, 4)
    a.ldr(12, 19, CTX["valid_w_cnt"])
    a.ldr_idx8(13, 12, 2)           # cnt_w = valid_w_cnt[z]
    a.add(14, 10, 13)               # z*B + cnt_w
    a.ldr(15, 19, CTX["boot_wind_cr"])
    a.str_d_idx8(6, 15, 14)
    a.add_imm(13, 13, 1)
    a.str_idx8(13, 12, 2)

    a.label("boot_z_next")
    a.add_imm(2, 2, 1)
    a.b("boot_z_loop")

    a.label("boot_b_next")
    a.add_imm(25, 25, 1)
    a.b("boot_b_loop")

    # 4. Extract zonal solar & wind CR 95% CIs from valid replicates only
    a.label("boot_ci_extract")
    a.movz(20, 0)
    a.adr(24, "const_doubles")
    a.label("boot_ci_z")
    a.ldr(0, 19, CTX["Z"])
    a.cmp(20, 0)
    a.b_cond("hs", "boot_done")
    a.ldr(21, 19, CTX["B"])
    a.mul(22, 20, 21); a.lsl_imm(22, 22, 3)
    a.ldr(25, 19, CTX["zstats"]); a.lsl_imm(0, 20, 8); a.add(25, 25, 0)

    # Solar CR CI
    a.ldr(0, 19, CTX["valid_s_cnt"])
    a.ldr_idx8(26, 0, 20)           # x26 = ns
    a.cbz(26, "boot_sol_zero")
    a.ldr(0, 19, CTX["boot_solar_cr"]); a.add(0, 0, 22)
    a.ldr(1, 19, CTX["sort_buf"])
    a.mov(2, 26)
    a.bl("copy_f64_neon")
    a.ldr(0, 19, CTX["sort_buf"]); a.mov(1, 26); a.bl("heapsort_f64")
    a.ldr(0, 19, CTX["sort_buf"]); a.mov(1, 26); a.ldr_d(0, 24, C_OFF["0.025"]); a.bl("quantile_sorted"); a.str_d(0, 25, 0xA8)
    a.ldr(0, 19, CTX["sort_buf"]); a.mov(1, 26); a.ldr_d(0, 24, C_OFF["0.975"]); a.bl("quantile_sorted"); a.str_d(0, 25, 0xB0)
    a.cmp(26, 21)
    a.b_cond("hs", "boot_wind_ci")
    a.ldr(0, 25, 0xF0)
    a.movz(1, 1 << 7)
    a.orr_r(0, 0, 1)
    a.str_(0, 25, 0xF0)
    a.b("boot_wind_ci")

    a.label("boot_sol_zero")
    a.fmov_d_zero(0)
    a.str_d(0, 25, 0xA8)
    a.str_d(0, 25, 0xB0)
    a.ldr(0, 25, 0xF0)
    a.movz(1, 1 << 4)
    a.orr_r(0, 0, 1)
    a.str_(0, 25, 0xF0)

    # Wind CR CI
    a.label("boot_wind_ci")
    a.ldr(0, 19, CTX["valid_w_cnt"])
    a.ldr_idx8(26, 0, 20)           # x26 = nw
    a.cbz(26, "boot_wnd_zero")
    a.ldr(0, 19, CTX["boot_wind_cr"]); a.add(0, 0, 22)
    a.ldr(1, 19, CTX["sort_buf"])
    a.mov(2, 26)
    a.bl("copy_f64_neon")
    a.ldr(0, 19, CTX["sort_buf"]); a.mov(1, 26); a.bl("heapsort_f64")
    a.ldr(0, 19, CTX["sort_buf"]); a.mov(1, 26); a.ldr_d(0, 24, C_OFF["0.025"]); a.bl("quantile_sorted"); a.str_d(0, 25, 0xC8)
    a.ldr(0, 19, CTX["sort_buf"]); a.mov(1, 26); a.ldr_d(0, 24, C_OFF["0.975"]); a.bl("quantile_sorted"); a.str_d(0, 25, 0xD0)
    a.cmp(26, 21)
    a.b_cond("hs", "boot_ci_next")
    a.ldr(0, 25, 0xF0)
    a.movz(1, 1 << 8)
    a.orr_r(0, 0, 1)
    a.str_(0, 25, 0xF0)
    a.b("boot_ci_next")

    a.label("boot_wnd_zero")
    a.fmov_d_zero(0)
    a.str_d(0, 25, 0xC8)
    a.str_d(0, 25, 0xD0)
    a.ldr(0, 25, 0xF0)
    a.movz(1, 1 << 5)
    a.orr_r(0, 0, 1)
    a.str_(0, 25, 0xF0)

    a.label("boot_ci_next")
    a.add_imm(20, 20, 1)
    a.b("boot_ci_z")

    a.label("boot_done")
    a.ldr(28, 19, CTX["stat_tmp"])
    a.ldp_sp(26, 27, 64)
    a.ldp_sp(24, 25, 48)
    a.ldp_sp(22, 23, 32)
    a.ldp_sp(20, 21, 16)
    a.ldp_post_sp(29, 30, 96)
    a.ret()

    # =========================================================================
    # copy_f64_neon(x0=src, x1=dst, x2=n) -- 4-double (32B) NEON copy leaf
    # =========================================================================
    a.label("copy_f64_neon")
    a.lsr_imm(3, 2, 2)        # n // 4
    a.cbz(3, "cp_rem2")
    a.label("cp_loop4")
    a.ldp_q_post(0, 1, 0, 32)
    a.stp_q_post(0, 1, 1, 32)
    a.subs_imm(3, 3, 1)
    a.b_cond("ne", "cp_loop4")
    a.label("cp_rem2")
    a.movz(4, 2)
    a.and_r(4, 2, 4)
    a.cbz(4, "cp_tail")
    a.ldr_q_post(0, 0, 16)
    a.str_q_post(0, 1, 16)
    a.label("cp_tail")
    a.movz(4, 1)
    a.and_r(4, 2, 4)
    a.cbz(4, "cp_done")
    a.ldr_d(0, 0, 0)
    a.str_d(0, 1, 0)
    a.label("cp_done")
    a.ret()

    # =========================================================================
    # compute_rolling_std_neon(x0=d, x1=pref, x2=n_win, x3=W, x4=out_traj, x5=sort_buf, x6=out3)
    # 8-accumulator (16 doubles/iter) NEON .2d centered rolling std dev with
    # post-indexed pointer streaming, branchless fmax, and bottom-tested loops.
    # =========================================================================
    a.label("compute_rolling_std_neon")
    a.stp_pre_sp(29, 30, -80)
    a.stp_sp(20, 21, 16)
    a.stp_sp(22, 23, 32)
    a.stp_sp(24, 25, 48)
    a.stp_sp(26, 27, 64)

    a.cbnz(2, "roll_nonzero")
    a.fmov_d_zero(0)
    a.str_d(0, 6, 0)
    a.str_d(0, 6, 8)
    a.str_d(0, 6, 16)
    a.b("roll_ret")

    a.label("roll_nonzero")
    a.mov(20, 0)  # d_cur
    a.mov(21, 1)  # pref_lo
    a.mov(22, 2)  # n_win
    a.mov(23, 3)  # W
    a.mov(24, 4)  # out_traj_cur
    a.mov(25, 5)  # sort_buf_cur
    a.mov(26, 6)  # out3
    a.mov(27, 5)  # sort_buf_base (preserved for heapsort/quantile)

    a.adr(7, "const_doubles")
    a.ldr_d(18, 7, C_OFF["1.0"])
    a.ucvtf_d(19, 23)
    a.fdiv_d(19, 18, 19)          # d19 = 1/W
    a.sub_imm(7, 23, 1)
    a.ucvtf_d(20, 7)
    a.fdiv_d(20, 18, 20)          # d20 = 1/(W-1)

    a.fmov_d_zero(21)             # d21 = sum_v
    a.fmov_d_zero(22)             # d22 = max_v (>= 0 always since sd >= 0)

    a.lsr_imm(12, 23, 4)          # W // 16
    a.movz(13, 15)
    a.and_r(13, 23, 13)
    a.lsr_imm(14, 13, 3)          # has_8_tail = (W % 16) // 8
    a.movz(15, 7)
    a.and_r(15, 23, 15)           # W % 8

    a.add(9, 21, 23, lsl=3)       # x9 = pref_hi = pref + W
    a.mov(8, 22)                  # x8 = remaining windows = n_win

    a.label("roll_i_loop")
    # mu = (*pref_hi++ - *pref_lo++) * inv_w
    a.ldr_d_post(0, 9, 8)
    a.ldr_d_post(1, 21, 8)
    a.fsub_d(0, 0, 1)
    a.fmul_d(16, 0, 19)
    a.dup_2d_elem0(16, 16)

    a.mov(10, 20)                 # p = d_cur
    a.add_imm(20, 20, 8)          # d_cur += 1 double for next window
    a.mov(11, 12)                 # cnt16 = W // 16
    a.cbz(11, "roll_zero_tail8")

    # Peel first 16-double chunk with fmul.2d (eliminates 8 zeroing ops + breaks dep chain)
    a.ldp_q(4, 5, 10, 0)
    a.ldp_q(6, 7, 10, 32)
    a.fsub_2d(4, 4, 16)
    a.fsub_2d(5, 5, 16)
    a.fsub_2d(6, 6, 16)
    a.fsub_2d(7, 7, 16)
    a.ldp_q(28, 29, 10, 64)
    a.ldp_q(30, 31, 10, 96)
    a.add_imm(10, 10, 128)
    a.fmul_2d(0, 4, 4)
    a.fmul_2d(1, 5, 5)
    a.fmul_2d(2, 6, 6)
    a.fmul_2d(3, 7, 7)
    a.fsub_2d(28, 28, 16)
    a.fsub_2d(29, 29, 16)
    a.fsub_2d(30, 30, 16)
    a.fsub_2d(31, 31, 16)
    a.fmul_2d(24, 28, 28)
    a.fmul_2d(25, 29, 29)
    a.fmul_2d(26, 30, 30)
    a.fmul_2d(27, 31, 31)
    a.subs_imm(11, 11, 1)
    a.b_cond("eq", "roll_chk_tail8")

    a.label("roll_j16_loop")
    a.ldp_q(4, 5, 10, 0)
    a.ldp_q(6, 7, 10, 32)
    a.fsub_2d(4, 4, 16)
    a.fsub_2d(5, 5, 16)
    a.fsub_2d(6, 6, 16)
    a.fsub_2d(7, 7, 16)
    a.ldp_q(28, 29, 10, 64)
    a.ldp_q(30, 31, 10, 96)
    a.add_imm(10, 10, 128)
    a.fmla_2d(0, 4, 4)
    a.fmla_2d(1, 5, 5)
    a.fmla_2d(2, 6, 6)
    a.fmla_2d(3, 7, 7)
    a.fsub_2d(28, 28, 16)
    a.fsub_2d(29, 29, 16)
    a.fsub_2d(30, 30, 16)
    a.fsub_2d(31, 31, 16)
    a.fmla_2d(24, 28, 28)
    a.fmla_2d(25, 29, 29)
    a.fmla_2d(26, 30, 30)
    a.fmla_2d(27, 31, 31)
    a.subs_imm(11, 11, 1)
    a.b_cond("ne", "roll_j16_loop")

    a.label("roll_chk_tail8")
    a.cbz(14, "roll_tail_chk")
    a.ldp_q(4, 5, 10, 0)
    a.ldp_q(6, 7, 10, 32)
    a.add_imm(10, 10, 64)
    a.fsub_2d(4, 4, 16)
    a.fsub_2d(5, 5, 16)
    a.fsub_2d(6, 6, 16)
    a.fsub_2d(7, 7, 16)
    a.fmla_2d(0, 4, 4)
    a.fmla_2d(1, 5, 5)
    a.fmla_2d(2, 6, 6)
    a.fmla_2d(3, 7, 7)

    a.label("roll_tail_chk")
    a.fadd_2d(0, 0, 24)
    a.fadd_2d(1, 1, 25)
    a.fadd_2d(2, 2, 26)
    a.fadd_2d(3, 3, 27)
    a.fadd_2d(0, 0, 1)
    a.fadd_2d(2, 2, 3)
    a.fadd_2d(0, 0, 2)
    a.faddp_d(0, 0)

    a.cbz(15, "roll_sd_store")
    a.mov(11, 15)
    a.label("roll_j1_loop")
    a.ldr_d_post(4, 10, 8)
    a.fsub_d(4, 4, 16)
    a.fmadd_d(0, 4, 4, 0)
    a.subs_imm(11, 11, 1)
    a.b_cond("ne", "roll_j1_loop")

    a.label("roll_sd_store")
    a.fmul_d(0, 0, 20)
    a.fsqrt_d(0, 0)
    a.str_d_post(0, 24, 8)
    a.str_d_post(0, 25, 8)
    a.fadd_d(21, 21, 0)
    a.fmax_d(22, 22, 0)
    a.subs_imm(8, 8, 1)
    a.b_cond("ne", "roll_i_loop")

    # Save mean and max before heapsort/quantile
    a.ucvtf_d(0, 22)
    a.fdiv_d(21, 21, 0)
    a.str_d(21, 26, 0)
    a.str_d(22, 26, 8)

    a.mov(0, 27)
    a.mov(1, 22)
    a.bl("heapsort_f64")

    a.mov(0, 27)
    a.mov(1, 22)
    a.adr(7, "const_doubles")
    a.ldr_d(0, 7, C_OFF["0.95"])
    a.bl("quantile_sorted")
    a.str_d(0, 26, 16)

    a.label("roll_ret")
    a.ldp_sp(26, 27, 64)
    a.ldp_sp(24, 25, 48)
    a.ldp_sp(22, 23, 32)
    a.ldp_sp(20, 21, 16)
    a.ldp_post_sp(29, 30, 80)
    a.ret()

    # Cold path for W < 16 (keeps roll_j16_loop -> roll_chk_tail8 branchless fall-through)
    a.label("roll_zero_tail8")
    for vr in (0, 1, 2, 3, 24, 25, 26, 27):
        a.movi_2d_zero(vr)
    a.b("roll_chk_tail8")

    # =========================================================================
    # run_pairs_engine(x19=&Ctx)
    # =========================================================================
    a.label("run_pairs_engine")
    a.stp_pre_sp(29, 30, -96)
    a.stp_sp(20, 21, 16)
    a.stp_sp(22, 23, 32)
    a.stp_sp(24, 25, 48)
    a.stp_sp(26, 27, 64)
    a.str_(28, 19, CTX["stat_tmp"])

    a.movz(20, 0)
    a.movz(22, 0)

    a.label("pair_a_loop")
    a.ldr(0, 19, CTX["Z"])
    a.sub_imm(0, 0, 1)
    a.cmp(20, 0)
    a.b_cond("hs", "pairs_done")

    a.add_imm(21, 20, 1)
    a.label("pair_b_loop")
    a.ldr(0, 19, CTX["Z"])
    a.cmp(21, 0)
    a.b_cond("hs", "pair_a_next")

    a.ldr(23, 19, CTX["T"])
    a.mul(0, 20, 23); a.lsl_imm(0, 0, 3)
    a.ldr(24, 19, CTX["lbmp"]); a.add(24, 24, 0)
    a.mul(1, 21, 23); a.lsl_imm(1, 1, 3)
    a.ldr(25, 19, CTX["lbmp"]); a.add(25, 25, 1)

    a.movz(0, 160)
    a.mul(0, 22, 0)
    a.ldr(26, 19, CTX["pstats"]); a.add(26, 26, 0)
    a.str_(20, 26, 0x00)
    a.str_(21, 26, 0x08)

    # NEON .2d pass: d = pb - pa -> spread_buf & sort_buf, sum_d, min, max, pos_cnt
    a.mov(0, 24)
    a.mov(1, 25)
    a.ldr(2, 19, CTX["spread_buf"])
    a.ldr(3, 19, CTX["sort_buf"])
    a.movi_2d_zero(0)
    a.movi_2d_zero(3)
    a.movi_2d_zero(4)
    a.ldr_d(1, 1, 0)
    a.ldr_d(5, 0, 0)
    a.fsub_d(1, 1, 5)
    a.dup_2d_elem0(1, 1)
    a.dup_2d_elem0(2, 1)

    a.lsr_imm(4, 23, 1)
    a.cbz(4, "pr_p1_tail")
    a.label("pr_p1_loop")
    a.ldr_q_post(5, 1, 16)
    a.ldr_q_post(6, 0, 16)
    a.fsub_2d(5, 5, 6)
    a.str_q_post(5, 2, 16)
    a.str_q_post(5, 3, 16)
    a.fadd_2d(0, 0, 5)
    a.fmin_2d(1, 1, 5)
    a.fmax_2d(2, 2, 5)
    a.fcmgt_2d(7, 5, 4)
    a.sub_2d(3, 3, 7)
    a.subs_imm(4, 4, 1)
    a.b_cond("ne", "pr_p1_loop")

    a.label("pr_p1_tail")
    a.faddp_d(0, 0)
    a.fminp_d(1, 1)
    a.fmaxp_d(2, 2)
    a.umov_x_d(27, 3, 0); a.umov_x_d(5, 3, 1); a.add(27, 27, 5)

    a.movz(5, 1)
    a.and_r(5, 23, 5)
    a.cbz(5, "pr_p1_done")
    a.ldr_d(5, 1, 0); a.ldr_d(6, 0, 0); a.fsub_d(5, 5, 6)
    a.str_d(5, 2, 0); a.str_d(5, 3, 0)
    a.fadd_d(0, 0, 5); a.fmin_d(1, 1, 5); a.fmax_d(2, 2, 5)
    a.fcmp_d_zero(5); a.cinc(27, 27, "gt")

    a.label("pr_p1_done")
    a.ldr_d(16, 19, CTX["inv_T"])
    a.fmul_d(17, 0, 16)
    a.str_d(17, 26, 0x10)
    a.str_d(1, 26, 0x20)
    a.str_d(2, 26, 0x28)
    a.ucvtf_d(3, 27)
    a.fmul_d(3, 3, 16)
    a.str_d(3, 26, 0x50)

    # Prefix sum + sign-reversal count on spread_buf (post-indexed)
    a.ldr(0, 19, CTX["spread_buf"])
    a.ldr(1, 19, CTX["pref_buf"])
    a.fmov_d_zero(0)
    a.str_d_post(0, 1, 8)
    a.movz(28, 0)
    a.ldr_d_post(1, 0, 8)         # prev = spread_buf[0]
    a.fadd_d(0, 0, 1)
    a.str_d_post(0, 1, 8)
    a.sub_imm(2, 23, 1)           # remaining = T - 1 (>= 23)
    a.label("pr_pref_loop")
    a.ldr_d_post(2, 0, 8)         # dv
    a.fadd_d(0, 0, 2)
    a.str_d_post(0, 1, 8)
    a.fcmp_d_zero(2)
    a.b_cond("gt", "pr_chk_prev_neg")
    a.b_cond("lt", "pr_chk_prev_pos")
    a.b("pr_pref_next")
    a.label("pr_chk_prev_neg")
    a.fcmp_d_zero(1)
    a.cinc(28, 28, "lt")
    a.b("pr_pref_next")
    a.label("pr_chk_prev_pos")
    a.fcmp_d_zero(1)
    a.cinc(28, 28, "gt")
    a.label("pr_pref_next")
    a.fmov_d(1, 2)
    a.subs_imm(2, 2, 1)
    a.b_cond("ne", "pr_pref_loop")

    a.ucvtf_d(0, 28)
    a.ldr_d(1, 19, CTX["inv_Tm1"])
    a.fmul_d(0, 0, 1)
    a.str_d(0, 26, 0x58)

    # NEON .2d centered spread std dev
    a.ldr(0, 19, CTX["spread_buf"])
    a.dup_2d_elem0(18, 17)
    a.movi_2d_zero(0)
    a.lsr_imm(1, 23, 1)
    a.cbz(1, "pr_std_tail")
    a.label("pr_std_loop")
    a.ldr_q_post(2, 0, 16)
    a.fsub_2d(2, 2, 18)
    a.fmla_2d(0, 2, 2)
    a.subs_imm(1, 1, 1)
    a.b_cond("ne", "pr_std_loop")
    a.label("pr_std_tail")
    a.faddp_d(0, 0)
    a.movz(2, 1)
    a.and_r(2, 23, 2)
    a.cbz(2, "pr_std_done")
    a.ldr_d(2, 0, 0)
    a.fsub_d(2, 2, 17)
    a.fmadd_d(0, 2, 2, 0)
    a.label("pr_std_done")
    a.ldr_d(1, 19, CTX["inv_Tm1"])
    a.fmul_d(0, 0, 1)
    a.fsqrt_d(0, 0)
    a.str_d(0, 26, 0x18)

    # Sort sort_buf for P05, P50, P95, P99
    a.ldr(0, 19, CTX["sort_buf"])
    a.mov(1, 23)
    a.bl("heapsort_f64")
    a.adr(27, "const_doubles")
    for cname, poff in [("0.05", 0x30), ("0.50", 0x38), ("0.95", 0x40), ("0.99", 0x48)]:
        a.ldr(0, 19, CTX["sort_buf"])
        a.mov(1, 23)
        a.ldr_d(0, 27, C_OFF[cname])
        a.bl("quantile_sorted")
        a.str_d(0, 26, poff)

    # Bootstrap pair spread CI
    a.ldr(28, 19, CTX["B"])
    a.cbnz(28, "pr_boot_ci")
    a.ldr_d(0, 26, 0x10)
    a.str_d(0, 26, 0x60)
    a.str_d(0, 26, 0x68)
    a.b("pr_rolling")

    a.label("pr_boot_ci")
    a.mul(0, 20, 28); a.lsl_imm(0, 0, 3)
    a.ldr(1, 19, CTX["boot_mean_P"]); a.add(1, 1, 0)
    a.mul(0, 21, 28); a.lsl_imm(0, 0, 3)
    a.ldr(2, 19, CTX["boot_mean_P"]); a.add(2, 2, 0)
    a.ldr(3, 19, CTX["sort_buf"])
    a.lsr_imm(4, 28, 1)
    a.cbz(4, "pr_bci_tail")
    a.label("pr_bci_loop")
    a.ldr_q_post(0, 2, 16)
    a.ldr_q_post(1, 1, 16)
    a.fsub_2d(0, 0, 1)
    a.str_q_post(0, 3, 16)
    a.subs_imm(4, 4, 1)
    a.b_cond("ne", "pr_bci_loop")
    a.label("pr_bci_tail")
    a.movz(5, 1)
    a.and_r(5, 28, 5)
    a.cbz(5, "pr_bci_sort")
    a.ldr_d(0, 2, 0); a.ldr_d(1, 1, 0); a.fsub_d(0, 0, 1); a.str_d(0, 3, 0)
    a.label("pr_bci_sort")
    a.ldr(0, 19, CTX["sort_buf"]); a.mov(1, 28); a.bl("heapsort_f64")
    a.ldr(0, 19, CTX["sort_buf"]); a.mov(1, 28); a.ldr_d(0, 27, C_OFF["0.025"]); a.bl("quantile_sorted"); a.str_d(0, 26, 0x60)
    a.ldr(0, 19, CTX["sort_buf"]); a.mov(1, 28); a.ldr_d(0, 27, C_OFF["0.975"]); a.bl("quantile_sorted"); a.str_d(0, 26, 0x68)

    # Rolling 168h & 720h volatility trajectories (8-accumulator NEON .2d)
    a.label("pr_rolling")
    a.ldr(0, 19, CTX["spread_buf"])
    a.ldr(1, 19, CTX["pref_buf"])
    a.ldr(2, 19, CTX["r168_len"])
    a.movz(3, 168)
    a.mul(4, 22, 2); a.lsl_imm(4, 4, 3)
    a.ldr(5, 19, CTX["roll168_all"]); a.add(4, 5, 4)
    a.ldr(5, 19, CTX["sort_buf"])
    a.add_imm(6, 26, 0x70)
    a.bl("compute_rolling_std_neon")

    a.ldr(0, 19, CTX["spread_buf"])
    a.ldr(1, 19, CTX["pref_buf"])
    a.ldr(2, 19, CTX["r720_len"])
    a.movz(3, 720)
    a.mul(4, 22, 2); a.lsl_imm(4, 4, 3)
    a.ldr(5, 19, CTX["roll720_all"]); a.add(4, 5, 4)
    a.ldr(5, 19, CTX["sort_buf"])
    a.add_imm(6, 26, 0x88)
    a.bl("compute_rolling_std_neon")

    a.add_imm(22, 22, 1)
    a.add_imm(21, 21, 1)
    a.b("pair_b_loop")

    a.label("pair_a_next")
    a.add_imm(20, 20, 1)
    a.b("pair_a_loop")

    a.label("pairs_done")
    a.ldr(28, 19, CTX["stat_tmp"])
    a.ldp_sp(26, 27, 64)
    a.ldp_sp(24, 25, 48)
    a.ldp_sp(22, 23, 32)
    a.ldp_sp(20, 21, 16)
    a.ldp_post_sp(29, 30, 96)
    a.ret()

    # Read-only double constants inside __TEXT (pad __text with ARM64 NOP if odd word count)
    if len(a.code) % 8 != 0:
        a.emit(0xD503201F)  # nop
    a.label("const_doubles")
    a.emit_f64_data(CONST_DOUBLES)

    return a.resolve()


def pack_macho_arm64(code_and_rodata: bytes, out_path: Path) -> None:
    page = 0x4000
    code_off = 0x400
    text_size = ((code_off + len(code_and_rodata) + page - 1) // page) * page
    vm_text = 0x100000000

    rodata_len = len(CONST_DOUBLES) * 8
    pure_code_len = len(code_and_rodata) - rodata_len

    def seg64(name: str, vmaddr: int, vmsize: int, fileoff: int, filesize: int, maxprot: int, initprot: int, nsects: int) -> bytes:
        return struct.pack(
            "<II16sQQQQiiii",
            0x19, 72 + nsects * 80, name.encode().ljust(16, b"\x00"),
            vmaddr, vmsize, fileoff, filesize, maxprot, initprot, nsects, 0,
        )

    def sect64(sectname: str, segname: str, addr: int, size: int, offset: int, align: int, flags: int) -> bytes:
        return struct.pack(
            "<16s16sQQIIIIIIII",
            sectname.encode().ljust(16, b"\x00"),
            segname.encode().ljust(16, b"\x00"),
            addr, size, offset, align, 0, 0, flags, 0, 0, 0,
        )

    def dylinker(path: str) -> bytes:
        b = path.encode() + b"\x00"
        sz = (12 + len(b) + 7) & ~7
        return struct.pack("<III", 0xE, sz, 12) + b.ljust(sz - 12, b"\x00")

    lc_pz = seg64("__PAGEZERO", 0, vm_text, 0, 0, 0, 0, 0)
    lc_text = (
        seg64("__TEXT", vm_text, text_size, 0, text_size, 5, 5, 2)
        + sect64("__text", "__TEXT", vm_text + code_off, pure_code_len, code_off, 2, 0x80000400)
        + sect64("__const", "__TEXT", vm_text + code_off + pure_code_len, rodata_len, code_off + pure_code_len, 3, 0)
    )
    lc_le = seg64("__LINKEDIT", vm_text + text_size, page, text_size, 0, 1, 1, 0)
    lc_dyld = dylinker("/usr/lib/dyld")
    lc_main = struct.pack("<IIQQ", 0x80000028, 24, code_off, 0)
    lc_bv = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)
    lc_sym = struct.pack("<IIIIII", 0x2, 24, 0, 0, 0, 0)
    lc_info = struct.pack("<IIIIIIIIIIII", 0x80000022, 48, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    uuid_bytes = hashlib.sha256(code_and_rodata).digest()[:16]
    lc_uuid = struct.pack("<II", 0x1B, 24) + uuid_bytes

    lcs_list = [lc_pz, lc_text, lc_le, lc_dyld, lc_main, lc_bv, lc_uuid, lc_sym, lc_info]
    lcs = b"".join(lcs_list)
    assert 32 + len(lcs) <= code_off, f"Load commands overflow code_off ({32+len(lcs)} > {code_off})"

    hdr = struct.pack(
        "<IIIIIIII",
        0xFEEDFACF, 0x0100000C, 0, 2, len(lcs_list), len(lcs),
        0x00200085,  # MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE
        0,
    )

    buf = bytearray(text_size)
    buf[0:32] = hdr
    buf[32:32 + len(lcs)] = lcs
    buf[code_off:code_off + len(code_and_rodata)] = code_and_rodata

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    os.chmod(out_path, 0o755)
    subprocess.run(["codesign", "-s", "-", "--force", str(out_path)], check=True, capture_output=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Emit raw Apple Silicon ARM64+NEON Mach-O lmpstats binary.")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUT, help="Output Mach-O path.")
    args = parser.parse_args()

    blob = emit_program()
    pack_macho_arm64(blob, args.output)
    sz = args.output.stat().st_size
    print(f"Emitted {args.output} ({sz:,} bytes; code+rodata={len(blob):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
