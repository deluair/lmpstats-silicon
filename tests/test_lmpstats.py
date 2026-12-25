"""Comprehensive verification & regression suite for lmpstats-silicon.

Covers:
  - Fail-closed exact-set manifest validation (48 raw ZIPs + 2 derived files) & CLI mutual exclusion
  - Shipped Mach-O binary integrity (size, nm -u, otool -L, codesign, reproducible __TEXT, operand-aware disassembly)
  - Class-A (< 1e-12) oracle verification across ARM64+NEON, matched 8-acc NEON-C, and Scalar-C
  - Exact NYISO 2025 Total LBMP vs Congestion vs Losses corridor decomposition
  - All exact exit codes 0..11 (including 6, 10, 11, negative solar, and 1e100 finite overflow)
  - Odd T, odd B, B=0, zero load/solar/wind/variance, near-zero mean, and partial bootstrap replicate exclusion
  - Exact README-vs-JSON receipt synchronization & zero-self-exemption privacy hygiene
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.fetch_data as fd
from scripts.oracle import (
    FLAG_NEAR_ZERO_MEAN,
    FLAG_PARTIAL_BOOT_SOLAR,
    FLAG_UNSTABLE_SOLAR_CR,
    FLAG_ZERO_LOAD,
    FLAG_ZERO_SOLAR,
    FLAG_ZERO_VARIANCE,
    FLAG_ZERO_WIND,
    compare_results_detailed,
    compute_oracle,
    load_lmp1,
    load_lmpo,
)
from scripts.render_readme import render_readme

ARM64_BIN = ROOT / "dist" / "lmpstats_arm64"
NEON_C_BIN = ROOT / "baselines" / "c" / "lmpstats_c_simd"
SCALAR_C_BIN = ROOT / "baselines" / "c" / "lmpstats_c"
DATA_BIN = ROOT / "data" / "nyiso_2025_lmp.bin"
META_JSON = ROOT / "data" / "nyiso_2025_meta.json"
BENCH_JSON = ROOT / "data" / "benchmark_results.json"

ALL_BINS = [
    pytest.param(ARM64_BIN, id="arm64"),
    pytest.param(NEON_C_BIN, id="neon_c"),
    pytest.param(SCALAR_C_BIN, id="scalar_c"),
]


def make_lmp1(
    path: Path,
    Z: int = 2,
    T: int = 48,
    B: int = 50,
    L: int = 24,
    seed: int = 12345,
    t1: float = 100.0,
    t2: float = 250.0,
    eps: float = 1.0,
    magic: bytes = b"LMP1",
    ver: int = 1,
    flags: int = 0,
    lbmp: list[float] | None = None,
    mcl: list[float] | None = None,
    cong: list[float] | None = None,
    load: list[float] | None = None,
    solar: list[float] | None = None,
    wind: list[float] | None = None,
) -> Path:
    hdr = struct.pack("<4sIIIIIQdddQ", magic, ver, Z, T, B, L, seed, t1, t2, eps, flags)

    def mk(arr: list[float] | None, val: float) -> list[float]:
        return arr if arr is not None else [val] * (Z * T)

    p = mk(lbmp, 50.0)
    l_arr = mk(mcl, 1.0)
    c_arr = mk(cong, 2.0)
    q = mk(load, 1000.0)
    s = mk(solar, 100.0)
    w = wind if wind is not None else [500.0] * T
    with path.open("wb") as f:
        f.write(hdr)
        for vec in (p, l_arr, c_arr, q, s, w):
            f.write(struct.pack(f"<{len(vec)}d", *vec))
    return path


def run_bin(bpath: Path, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([str(bpath)] + args, check=False, capture_output=True)


# ---------------------------------------------------------------------------
# 1. Fail-closed exact-set manifest & CLI mutual exclusion
# ---------------------------------------------------------------------------
def test_manifest_verify_real_and_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Real manifest must pass strict exact-set verification (full raw+derived if data/raw exists, else derived-only)
    assert fd.verify_manifest(verify_raw=(ROOT / "data" / "raw").exists()) == 0

    real_manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))

    # Missing file
    monkeypatch.setattr(fd, "MANIFEST_PATH", tmp_path / "does_not_exist.json")
    assert fd.verify_manifest(verify_raw=False) == 1

    # Empty & malformed JSON
    for name, txt in [("empty.json", ""), ("bad.json", "{not-json"), ("list.json", "[]")]:
        p = tmp_path / name
        p.write_text(txt, encoding="utf-8")
        monkeypatch.setattr(fd, "MANIFEST_PATH", p)
        assert fd.verify_manifest(verify_raw=False) == 1

    # Missing derived entry (dataset omitted)
    m_miss_der = json.loads(json.dumps(real_manifest))
    m_miss_der["derived_files"] = [m_miss_der["derived_files"][1]]
    p = tmp_path / "miss_der.json"
    p.write_text(json.dumps(m_miss_der), encoding="utf-8")
    monkeypatch.setattr(fd, "MANIFEST_PATH", p)
    assert fd.verify_manifest(verify_raw=False) == 1

    # Extra derived entry
    m_extra_der = json.loads(json.dumps(real_manifest))
    m_extra_der["derived_files"].append({
        "relpath": "data/extra.bin",
        "bytes": 1,
        "sha256": "0" * 64,
    })
    p = tmp_path / "extra_der.json"
    p.write_text(json.dumps(m_extra_der), encoding="utf-8")
    monkeypatch.setattr(fd, "MANIFEST_PATH", p)
    assert fd.verify_manifest(verify_raw=False) == 1

    # Duplicate raw entry (January DAM repeated 48 times)
    m_dup_raw = json.loads(json.dumps(real_manifest))
    m_dup_raw["raw_sources"] = [m_dup_raw["raw_sources"][0]] * 48
    p = tmp_path / "dup_raw.json"
    p.write_text(json.dumps(m_dup_raw), encoding="utf-8")
    monkeypatch.setattr(fd, "MANIFEST_PATH", p)
    assert fd.verify_manifest(verify_raw=False) == 1

    # Extra raw entry (49 entries)
    m_extra_raw = json.loads(json.dumps(real_manifest))
    m_extra_raw["raw_sources"].append({
        "feed": "extra",
        "month": "202513",
        "relpath": "data/raw/extra.zip",
        "bytes": 1,
        "sha256": "a" * 64,
    })
    p = tmp_path / "extra_raw.json"
    p.write_text(json.dumps(m_extra_raw), encoding="utf-8")
    monkeypatch.setattr(fd, "MANIFEST_PATH", p)
    assert fd.verify_manifest(verify_raw=False) == 1

    # Corrupted derived hash
    m_bad_sha = json.loads(json.dumps(real_manifest))
    m_bad_sha["derived_files"][0]["sha256"] = "0" * 64
    p = tmp_path / "bad_sha.json"
    p.write_text(json.dumps(m_bad_sha), encoding="utf-8")
    monkeypatch.setattr(fd, "MANIFEST_PATH", p)
    assert fd.verify_manifest(verify_raw=False) == 1


def test_fetch_data_cli_mutual_exclusion() -> None:
    for bad_args in (
        ["--verify", "--download"],
        ["--verify", "--rebuild"],
        ["--download", "--refresh"],
        ["--download", "--derived-only"],
        ["--rebuild", "--derived-only"],
    ):
        cp = subprocess.run([sys.executable, str(ROOT / "scripts" / "fetch_data.py")] + bad_args, check=False, capture_output=True)
        assert cp.returncode == 2, f"Expected argparse exit 2 for {bad_args}, got {cp.returncode}"


# ---------------------------------------------------------------------------
# 2. Shipped binary hygiene, reproducibility & operand-aware disassembly
# ---------------------------------------------------------------------------
def test_shipped_arm64_binary_and_operand_aware_disassembly(tmp_path: Path) -> None:
    assert ARM64_BIN.exists()
    sz = ARM64_BIN.stat().st_size
    assert sz <= 65536, f"Binary too large: {sz}"

    # nm -u must exit 0 with empty stdout
    nm_cp = subprocess.run(["nm", "-u", str(ARM64_BIN)], check=False, capture_output=True, text=True)
    assert nm_cp.returncode == 0
    assert nm_cp.stdout.strip() == ""

    # otool -L must list zero dylibs
    ot_l = subprocess.check_output(["otool", "-L", str(ARM64_BIN)], text=True)
    dylibs = "".join(ot_l.splitlines()[1:]).strip()
    assert dylibs == "", f"Unexpected dylibs: {dylibs}"

    # codesign -vvv must validate
    cs_cp = subprocess.run(["codesign", "-vvv", str(ARM64_BIN)], check=False, capture_output=True, text=True)
    assert cs_cp.returncode == 0, cs_cp.stderr

    # Re-emit to temp dir and confirm exact __TEXT (__text + __const) reproduction without mutating dist/
    rebuilt = tmp_path / "rebuilt_arm64"
    subprocess.run(
        [sys.executable, str(ROOT / "src" / "lmpstats_arm64_emitter.py"), "-o", str(rebuilt)],
        check=True,
        capture_output=True,
    )
    shipped_text = ARM64_BIN.read_bytes()[:0x4000]
    rebuilt_text = rebuilt.read_bytes()[:0x4000]
    assert shipped_text == rebuilt_text, "Shipped dist/lmpstats_arm64 __TEXT diverges from emitter!"

    # Operand-aware disassembly audit
    dis = subprocess.check_output(["otool", "-tvj", str(ARM64_BIN)], text=True)
    insns = [l for l in dis.splitlines() if re.match(r"^[0-9a-f]{16}\s", l)]
    assert len(insns) > 500

    neon = [l for l in insns if ".2d" in l or ".16b" in l]
    assert len(neon) >= 100
    mnems = {l.split()[2] for l in neon}
    required = {
        "fadd.2d", "fsub.2d", "fmul.2d", "fmla.2d", "fmin.2d", "fmax.2d",
        "fcmlt.2d", "fcmgt.2d", "cmeq.2d", "and.16b", "orr.16b", "eor.16b", "sub.2d",
    }
    assert required.issubset(mnems), f"Missing NEON mnemonics: {required - mnems}"

    for line in insns:
        parts = line.split(None, 3)
        mnem = parts[2]
        ops = parts[3] if len(parts) > 3 else ""
        # Forbidden x18 / w18 platform register
        assert not re.search(r"\b[xw]18\b", ops), f"Forbidden x18/w18: {line}"
        # Zero undecoded / undefined instructions
        assert mnem not in (".long", "udf"), f"Undecoded/UDF instruction: {line}"
        # Operand-aware SP check
        if re.search(r"\bsp\b", ops):
            allowed_sp = (
                (mnem in ("sub", "add") and re.match(r"^sp,\s*sp,\s*#0x[0-9a-f]+$", ops))
                or (mnem == "mov" and ops == "x19, sp")
                or (mnem in ("stp", "ldp") and re.search(r"\[sp(,|\])", ops))
            )
            assert allowed_sp, f"Disallowed SP operand usage: {line}"
        # Operand-aware XZR/WZR check: never memory base, never destination outside zero-source fmov
        if re.search(r"\b[xw]zr\b", ops):
            assert not re.search(r"\[[xw]zr\b", ops), f"Forbidden XZR/WZR base register: {line}"
            allowed_zr = mnem == "fmov" and re.match(r"^d\d+,\s*xzr$", ops)
            assert allowed_zr, f"Unexpected XZR/WZR operand usage: {line}"


# ---------------------------------------------------------------------------
# 3. NYISO 2025 Oracle & Economic Decomposition Verification
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bpath", ALL_BINS)
def test_nyiso_2025_oracle_agreement_and_accounting(bpath: Path, tmp_path: Path) -> None:
    inp = load_lmp1(DATA_BIN)
    ref = compute_oracle(inp)
    out_p = tmp_path / f"{bpath.name}.lmpo"
    cp = run_bin(bpath, [str(DATA_BIN), str(out_p)])
    assert cp.returncode == 0, f"{bpath.name} rc={cp.returncode}"
    got = load_lmpo(out_p)
    d = compare_results_detailed(ref, got, tol=1e-12)
    assert d["pass"], f"{bpath.name} oracle failed: {d}"
    assert d["max_bounded_err"] < 1e-12
    assert d["max_true_rel_err"] < 1e-12
    # total_load_mwh is ~5e7 MWh (1 float64 ULP ~ 7.5e-9), so absolute error is O(1e-8)
    assert d["max_abs_err"] < 1e-6

    # Verify NYISO accounting identity LBMP = Energy + Losses + Congestion across all 11 zones
    for z in got["zones"]:
        resid = abs(z["tw_mean"] - (z["energy_mean"] + z["cong_mean"] + z["loss_mean"]))
        assert resid < 1e-12
        assert z["zone_flags"] == 0


# ---------------------------------------------------------------------------
# 4. Exact Exit Codes 0..11 (including 6, 10, 11, negative solar, 1e100 overflow)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bpath", ALL_BINS)
def test_exact_exit_codes_0_through_11(bpath: Path, tmp_path: Path) -> None:
    good = make_lmp1(tmp_path / "good.bin")
    good_sha = hashlib.sha256(good.read_bytes()).hexdigest()
    out_ok = tmp_path / "out.lmpo"

    # Exit 0: valid run
    assert run_bin(bpath, [str(good), str(out_ok)]).returncode == 0

    # Exit 1: bad argc (0, 1, 3 args)
    assert run_bin(bpath, []).returncode == 1
    assert run_bin(bpath, [str(good)]).returncode == 1
    assert run_bin(bpath, [str(good), str(out_ok), "extra"]).returncode == 1

    # Exit 2: nonexistent input
    assert run_bin(bpath, [str(tmp_path / "no_such_input.bin"), str(out_ok)]).returncode == 2

    # Exit 3: < 64B regular file
    short_f = tmp_path / "short.bin"
    short_f.write_bytes(b"LMP1" + b"\x00" * 16)
    assert run_bin(bpath, [str(short_f), str(out_ok)]).returncode == 3

    # Exit 4: invalid header variants
    for label, kw in [
        ("magic", {"magic": b"NOPE"}),
        ("ver", {"ver": 2}),
        ("flags", {"flags": 1}),
        ("z1", {"Z": 1}),
        ("z65", {"Z": 65}),
        ("t23", {"T": 23}),
        ("b_hi", {"B": 10001}),
        ("l0", {"L": 0}),
        ("l_gt_t", {"L": 49}),
        ("eps0", {"eps": 0.0}),
        ("eps_neg", {"eps": -0.5}),
        ("t1_nan", {"t1": float("nan")}),
        ("t1_gt_t2", {"t1": 300.0, "t2": 100.0}),
    ]:
        bf = make_lmp1(tmp_path / f"bad_{label}.bin", **kw)
        assert run_bin(bpath, [str(bf), str(out_ok)]).returncode == 4, f"{bpath.name}: {label}"

    # Exit 5: truncated and oversized payloads
    trunc = tmp_path / "trunc.bin"
    trunc.write_bytes(good.read_bytes()[:-8])
    over = tmp_path / "over.bin"
    over.write_bytes(good.read_bytes() + b"\x00" * 8)
    assert run_bin(bpath, [str(trunc), str(out_ok)]).returncode == 5
    assert run_bin(bpath, [str(over), str(out_ok)]).returncode == 5

    # Exit 6: non-regular input (directory)
    assert run_bin(bpath, [str(tmp_path), str(out_ok)]).returncode == 6

    # Exit 7: NaN, +Inf, -Inf in prices; negative Load, negative Solar, negative Wind
    p_nan = [50.0] * 96; p_nan[17] = float("nan")
    p_pinf = [50.0] * 96; p_pinf[95] = float("inf")
    p_ninf = [50.0] * 96; p_ninf[0] = float("-inf")
    q_neg = [1000.0] * 96; q_neg[33] = -0.01
    s_neg = [100.0] * 96; s_neg[12] = -0.25
    w_neg = [500.0] * 48; w_neg[47] = -1.0
    for label, kw in [
        ("p_nan", {"lbmp": p_nan}),
        ("p_pinf", {"lbmp": p_pinf}),
        ("p_ninf", {"lbmp": p_ninf}),
        ("q_neg", {"load": q_neg}),
        ("s_neg", {"solar": s_neg}),
        ("w_neg", {"wind": w_neg}),
    ]:
        nf = make_lmp1(tmp_path / f"nf_{label}.bin", **kw)
        assert run_bin(bpath, [str(nf), str(out_ok)]).returncode == 7, f"{bpath.name}: {label}"

    # Exit 8: unwritable/nonexistent output directory
    assert run_bin(bpath, [str(good), str(tmp_path / "no_dir" / "out.lmpo")]).returncode == 8

    # Exit 9: output aliases input (direct, hardlink, symlink) & leaves input untouched
    hard = tmp_path / "good_hard.bin"
    os.link(good, hard)
    sym = tmp_path / "good_sym.bin"
    os.symlink(good, sym)
    for alias_p in (good, hard, sym):
        assert run_bin(bpath, [str(good), str(alias_p)]).returncode == 9
        assert hashlib.sha256(good.read_bytes()).hexdigest() == good_sha

    # Exit 10: non-regular output (/dev/null)
    assert run_bin(bpath, [str(good), "/dev/null"]).returncode == 10

    # Exit 11: finite 1e100 LBMP kurtosis overflow regression -> MUST exit 11 & NOT truncate existing output!
    p_ov = [50.0] * 96
    p_ov[0] = 1e100
    f_ov = make_lmp1(tmp_path / "ov_1e100.bin", lbmp=p_ov)
    pre_existing = tmp_path / "keep_untouched.lmpo"
    sentinel = b"EXISTING_OUTPUT_MUST_SURVIVE_EXIT_11"
    pre_existing.write_bytes(sentinel)
    assert run_bin(bpath, [str(f_ov), str(pre_existing)]).returncode == 11
    assert pre_existing.read_bytes() == sentinel


# ---------------------------------------------------------------------------
# 5. Domain Edge Cases, Odd T / Odd B / B=0 & Partial Bootstrap Exclusion
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bpath", ALL_BINS)
def test_odd_dimensions_b0_and_domain_edge_cases(bpath: Path, tmp_path: Path) -> None:
    # Case A: Odd T=49, Odd B=51, plus negative prices, near-zero mean, zero load/solar/variance
    Z, T, B, L = 3, 49, 51, 24
    z0_p = [40.0 if i % 2 == 0 else -40.0 for i in range(T)]  # |mean| = 40/49 < 1.0
    z1_p = [50.0] * T                                         # zero variance
    z2_p = [-15.0 if i < 6 else (310.0 if i >= 45 else (125.0 if i >= 39 else 45.0 + 0.5 * i)) for i in range(T)]
    edge_f = make_lmp1(
        tmp_path / "edge_odd.bin",
        Z=Z, T=T, B=B, L=L,
        lbmp=z0_p + z1_p + z2_p,
        mcl=[0.5] * (Z * T),
        cong=[-1.0] * (Z * T),
        load=[1000.0] * T + [0.0] * T + [2000.0 + 10.0 * i for i in range(T)],
        solar=[200.0] * T + [0.0] * T + [150.0 if 6 <= (i % 24) <= 18 else 0.0 for i in range(T)],
        wind=[300.0 + 5.0 * i for i in range(T)],
    )
    ref = compute_oracle(load_lmp1(edge_f))
    out_e = tmp_path / f"edge_odd_{bpath.name}.lmpo"
    assert run_bin(bpath, [str(edge_f), str(out_e)]).returncode == 0
    got = load_lmpo(out_e)
    d = compare_results_detailed(ref, got, tol=1e-12)
    assert d["pass"], f"{bpath.name}: {d}"
    assert (got["zones"][0]["zone_flags"] & FLAG_NEAR_ZERO_MEAN) != 0
    assert (got["zones"][0]["zone_flags"] & FLAG_UNSTABLE_SOLAR_CR) != 0
    assert (got["zones"][1]["zone_flags"] & FLAG_ZERO_LOAD) != 0
    assert (got["zones"][1]["zone_flags"] & FLAG_ZERO_SOLAR) != 0
    assert (got["zones"][1]["zone_flags"] & FLAG_ZERO_VARIANCE) != 0

    # Case B: Odd T=171 (triggers 168h rolling vol with odd n_win=4) and B=0, plus zero wind
    Z2, T2 = 2, 171
    p2 = [40.0 + (i % 13) * 3.5 for i in range(T2)] + [55.0 + (i % 11) * 4.2 for i in range(T2)]
    b0_f = make_lmp1(
        tmp_path / "odd_t_b0.bin",
        Z=Z2, T=T2, B=0, L=24,
        lbmp=p2,
        wind=[0.0] * T2,
    )
    ref_b0 = compute_oracle(load_lmp1(b0_f))
    out_b0 = tmp_path / f"odd_t_b0_{bpath.name}.lmpo"
    assert run_bin(bpath, [str(b0_f), str(out_b0)]).returncode == 0
    got_b0 = load_lmpo(out_b0)
    d_b0 = compare_results_detailed(ref_b0, got_b0, tol=1e-12)
    assert d_b0["pass"], f"{bpath.name}: {d_b0}"
    assert got_b0["roll168_len"] == 4
    assert got_b0["roll720_len"] == 0
    assert (got_b0["zones"][0]["zone_flags"] & FLAG_ZERO_WIND) != 0

    # Case C: Sparse solar causing SOME bootstrap draws to have sum_S_b == 0 -> excluded (NOT injected as 0)
    Z3, T3, B3, L3 = 2, 72, 120, 24
    sparse_solar = ([100.0] * 12 + [0.0] * 60) + ([50.0] * 72)
    p3 = [50.0 + (i % 7) * 2.0 for i in range(T3)] + [60.0 + (i % 5) * 3.0 for i in range(T3)]
    sp_f = make_lmp1(tmp_path / "sparse_boot.bin", Z=Z3, T=T3, B=B3, L=L3, lbmp=p3, solar=sparse_solar)
    ref_sp = compute_oracle(load_lmp1(sp_f))
    out_sp = tmp_path / f"sparse_{bpath.name}.lmpo"
    assert run_bin(bpath, [str(sp_f), str(out_sp)]).returncode == 0
    got_sp = load_lmpo(out_sp)
    d_sp = compare_results_detailed(ref_sp, got_sp, tol=1e-12)
    assert d_sp["pass"], f"{bpath.name}: {d_sp}"
    assert (got_sp["zones"][0]["zone_flags"] & FLAG_PARTIAL_BOOT_SOLAR) != 0
    assert got_sp["zones"][0]["solar_cr_ci_lo"] > 0.5, "Undefined replicates must NOT inject 0.0 into CI!"


# ---------------------------------------------------------------------------
# 6. Receipt Sync, Assets, No Workflows & Zero-Self-Exemption Hygiene
# ---------------------------------------------------------------------------
def test_readme_receipts_assets_and_no_workflows() -> None:
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))

    # Deterministic tracked dataset & ARM64 binary SHAs must match files on disk on every host
    assert bench["dataset"]["sha256"] == hashlib.sha256(DATA_BIN.read_bytes()).hexdigest()
    assert bench["binaries"]["arm64_neon"]["sha256"] == hashlib.sha256(ARM64_BIN.read_bytes()).hexdigest()
    # Gitignored locally compiled C baselines (-mcpu=native) vary by host CPU / clang point release:
    # enforce exact C binary SHA equality on matching host+clang, and valid 64-hex hashes everywhere
    sha_re = re.compile(r"^[0-9a-f]{64}$")
    assert NEON_C_BIN.exists() and SCALAR_C_BIN.exists()
    assert sha_re.match(bench["binaries"]["c_neon"]["sha256"])
    assert sha_re.match(bench["binaries"]["c_scalar"]["sha256"])
    host_cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    host_clang = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
    if (
        host_cpu == bench["environment"]["cpu_brand"]
        and host_clang == bench["environment"]["clang"]
    ):
        assert bench["binaries"]["c_neon"]["sha256"] == hashlib.sha256(NEON_C_BIN.read_bytes()).hexdigest()
        assert bench["binaries"]["c_scalar"]["sha256"] == hashlib.sha256(SCALAR_C_BIN.read_bytes()).hexdigest()

    # Every engine must have 15 interleaved reps
    assert bench["binaries"]["arm64_neon"]["compute"]["n_reps"] == 15
    assert bench["binaries"]["c_neon"]["compute"]["n_reps"] == 15
    assert bench["binaries"]["c_scalar"]["compute"]["n_reps"] == 15
    assert bench["binaries"]["python_numpy_oracle"]["compute"]["n_reps"] == 15

    # Exact corridor decomposition present and sums to total LBMP spread
    hc = bench["nyiso_2025_findings"]["highlighted_corridors"]
    for key in ("nyc_west", "longil_west", "longil_north"):
        c = hc[key]
        assert abs(c["mean_spread"] - (c["cong_spread_mean"] + c["loss_spread_mean"])) < 1e-2
        assert c["p99_cong_spread"] > 0.0

    # README.md must match programmatic render verbatim (zero CI or metric drift!)
    expected_readme = render_readme(bench, meta)
    actual_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert actual_readme == expected_readme, "README.md is out of sync with data/benchmark_results.json!"

    # Visual assets & zero .github/workflows
    assert (ROOT / "assets" / "lmpstats_benchmark.png").stat().st_size > 10000
    assert (ROOT / "assets" / "header.jpg").stat().st_size > 10000
    assert not (ROOT / ".github" / "workflows").exists()


def test_repo_hygiene_zero_self_exemption() -> None:
    # Generic privacy patterns with NO literal machine names/personal prefixes and ZERO self-exemption!
    banned = re.compile(
        r"(?:/Users/|/home/)[A-Za-z0-9._-]+|"
        r"[A-Za-z0-9._%+-]+@(?:" + "gm" + "ail" + r"|" + "ya" + "hoo" + r"|" + "ic" + "loud" + r")\.com|"
        r"\b(?:" + "dot" + "files" + r")\b",
        re.IGNORECASE,
    )
    skip_suffixes = {".bin", ".png", ".jpg", ".lmpo", ".pyc"}
    skip_names = {"lmpstats_arm64", "lmpstats_c", "lmpstats_c_simd"}
    scanned = 0
    for p in ROOT.rglob("*"):
        if p.is_dir() or ".git" in p.parts or "raw" in p.parts or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        if p.suffix in skip_suffixes or p.name in skip_names:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        m = banned.search(txt)
        assert m is None, f"Hygiene leak ({m.group(0)!r}) in {p.relative_to(ROOT)}"
        scanned += 1
    assert scanned >= 10
