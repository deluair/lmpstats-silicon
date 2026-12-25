#!/usr/bin/env python3
"""Interleaved multi-rep benchmark harness for lmpstats-silicon.

Runs 15 interleaved measurement repetitions (after 2 interleaved warmups) across ALL 4 engines:
  1. dist/lmpstats_arm64 (raw Python-emitted ARM64+NEON Mach-O, zero libc/libm)
  2. baselines/c/lmpstats_c_simd (matched 8-accumulator NEON-C, clang -O3 -mcpu=native)
  3. baselines/c/lmpstats_c (matched Scalar-C, clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize)
  4. Independent Python/NumPy oracle (scripts/oracle.py)

Records live CNTFRQ_EL0 per binary, converts ticks to nanoseconds using
overflow-safe integer arithmetic, verifies Class-A (< 1e-12) oracle agreement
(reporting bounded, true unfloored relative, and absolute error), computes
exact NYISO corridor Total/Congestion/Losses decompositions and L=168h
block-length sensitivity CIs, and writes `data/benchmark_results.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.oracle import (
    compare_results_detailed,
    compute_oracle,
    load_lmp1,
    load_lmpo,
    splitmix64_indices,
)

DATA_BIN = ROOT / "data" / "nyiso_2025_lmp.bin"
META_JSON = ROOT / "data" / "nyiso_2025_meta.json"
OUT_JSON = ROOT / "data" / "benchmark_results.json"

ARM64_BIN = ROOT / "dist" / "lmpstats_arm64"
NEON_C_BIN = ROOT / "baselines" / "c" / "lmpstats_c_simd"
SCALAR_C_BIN = ROOT / "baselines" / "c" / "lmpstats_c"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ticks_to_ns_safe(ticks: int, freq: int) -> int:
    if freq <= 0:
        raise ValueError(f"Invalid CNTFRQ_EL0: {freq}")
    return (ticks // freq) * 1_000_000_000 + ((ticks % freq) * 1_000_000_000) // freq


def count_otool_insns(bin_path: Path) -> dict:
    txt = subprocess.check_output(["otool", "-tvj", str(bin_path)], text=True)
    insns = [l for l in txt.splitlines() if re.match(r"^[0-9a-f]{16}\s", l)]
    neon = [l for l in insns if ".2d" in l or ".16b" in l]
    mnems = sorted({l.split()[2] for l in neon})
    return {
        "total_instructions": len(insns),
        "neon_vec_instructions": len(neon),
        "neon_mnemonics": mnems,
    }


def summarize_ns(samples_ns: list[int]) -> dict:
    ms = [x / 1e6 for x in samples_ns]
    s = sorted(ms)
    n = len(s)
    return {
        "n_reps": n,
        "median_ms": round(statistics.median(s), 4),
        "min_ms": round(s[0], 4),
        "max_ms": round(s[-1], 4),
        "mean_ms": round(statistics.mean(s), 4),
        "stdev_ms": round(statistics.stdev(s), 4) if n > 1 else 0.0,
        "p95_ms": round(s[min(n - 1, int(0.95 * (n - 1)))], 4),
        "samples_ms": [round(x, 4) for x in ms],
    }


def count_midnight_aligned_blocks(inp: dict) -> dict:
    """Count how many L=24h moving blocks start at local midnight (00:00 Eastern)."""
    T = inp["n_hours"]
    B = inp["n_boot"]
    L = inp["block_len"]
    M = T - L + 1
    K = T // L
    idx = splitmix64_indices(inp["seed"], B, K, M)
    # Build UTC epoch hours for 2025 (matching fetch_data.py)
    start_utc = int(dt.datetime(2025, 1, 1, 5, 0, tzinfo=dt.timezone.utc).timestamp())
    # Eastern DST transitions in 2025
    dst_start_utc = int(dt.datetime(2025, 3, 9, 7, 0, tzinfo=dt.timezone.utc).timestamp())
    dst_end_utc = int(dt.datetime(2025, 11, 2, 6, 0, tzinfo=dt.timezone.utc).timestamp())
    is_midnight = np.zeros(T, dtype=bool)
    for t in range(T):
        ts = start_utc + t * 3600
        off = -4 if (dst_start_utc <= ts < dst_end_utc) else -5
        local_dt = dt.datetime.fromtimestamp(ts, tz=dt.timezone(dt.timedelta(hours=off)))
        if local_dt.hour == 0:
            is_midnight[t] = True
    aligned = int(np.sum(is_midnight[idx]))
    total = int(idx.size)
    return {
        "midnight_aligned_blocks": aligned,
        "total_sampled_blocks": total,
        "midnight_aligned_pct": round(100.0 * aligned / total, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run interleaved multi-rep benchmark across all 4 engines.")
    parser.add_argument("--warmup", type=int, default=2, help="Interleaved warmup reps (default 2).")
    parser.add_argument("--reps", type=int, default=15, help="Interleaved measurement reps for ALL engines (default 15).")
    args = parser.parse_args()

    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    znames = [z["name"] for z in meta["zones"]]
    inp = load_lmp1(DATA_BIN)

    native_targets = [
        ("arm64_neon", ARM64_BIN),
        ("c_neon", NEON_C_BIN),
        ("c_scalar", SCALAR_C_BIN),
    ]
    all_engines = ["arm64_neon", "c_neon", "c_scalar", "python_numpy_oracle"]
    bin_map = dict(native_targets)

    compute_ns: dict[str, list[int]] = {k: [] for k in all_engines}
    total_ns: dict[str, list[int]] = {k: [] for k, _ in native_targets}
    wall_ns: dict[str, list[int]] = {k: [] for k, _ in native_targets}
    freqs: dict[str, int] = {}
    kflags: dict[str, int] = {}
    oracle_checks: dict[str, dict] = {}
    ref = None

    with tempfile.TemporaryDirectory(prefix="lmpstats_bench_") as tmpdir:
        tmp = Path(tmpdir)
        out_paths = {k: tmp / f"{k}.lmpo" for k, _ in native_targets}

        # Interleaved warmup across all 4 engines
        for _ in range(args.warmup):
            for k in all_engines:
                if k == "python_numpy_oracle":
                    ref = compute_oracle(inp)
                else:
                    subprocess.run([str(bin_map[k]), str(DATA_BIN), str(out_paths[k])], check=True)

        if ref is None:
            ref = compute_oracle(inp)

        # Verify Class-A oracle match once per binary before timing loop
        for k, _ in native_targets:
            got = load_lmpo(out_paths[k])
            chk = compare_results_detailed(ref, got, tol=1e-12)
            if not chk["pass"]:
                raise RuntimeError(f"Oracle mismatch for {k}: {chk}")
            oracle_checks[k] = chk
            freqs[k] = int(got["cntfrq_el0"])
            kflags[k] = int(got["kernel_flags"])

        # Interleaved measurement reps across ALL 4 engines (rotating order each rep)
        for rep in range(args.reps):
            order = all_engines[rep % len(all_engines):] + all_engines[:rep % len(all_engines)]
            for k in order:
                if k == "python_numpy_oracle":
                    t0 = time.perf_counter_ns()
                    compute_oracle(inp)
                    compute_ns[k].append(time.perf_counter_ns() - t0)
                else:
                    t0 = time.perf_counter_ns()
                    subprocess.run([str(bin_map[k]), str(DATA_BIN), str(out_paths[k])], check=True)
                    w_ns = time.perf_counter_ns() - t0
                    got = load_lmpo(out_paths[k])
                    f_hz = int(got["cntfrq_el0"])
                    freqs[k] = f_hz
                    compute_ns[k].append(ticks_to_ns_safe(int(got["compute_ticks"]), f_hz))
                    total_ns[k].append(ticks_to_ns_safe(int(got["total_ticks"]), f_hz))
                    wall_ns[k].append(w_ns)

        arm_out = load_lmpo(out_paths["arm64_neon"])

    # Compute L=168h (weekly block) sensitivity CIs for honest disclosure
    inp_168 = dict(inp)
    inp_168["block_len"] = 168
    ref_168 = compute_oracle(inp_168)
    sensitivity_168 = []
    for i, z in enumerate(ref_168["zones"]):
        sensitivity_168.append({
            "letter": meta["zones"][i]["letter"],
            "name": znames[i],
            "solar_cap_rate": z["solar_cap_rate"],
            "solar_cr_ci_lo_168h": z["solar_cr_ci_lo"],
            "solar_cr_ci_hi_168h": z["solar_cr_ci_hi"],
            "wind_cap_rate": z["wind_cap_rate"],
            "wind_cr_ci_lo_168h": z["wind_cr_ci_lo"],
            "wind_cr_ci_hi_168h": z["wind_cr_ci_hi"],
        })

    midnight_stats = count_midnight_aligned_blocks(inp)

    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()

    arm_med = summarize_ns(compute_ns["arm64_neon"])["median_ms"]
    c_neon_med = summarize_ns(compute_ns["c_neon"])["median_ms"]
    c_scalar_med = summarize_ns(compute_ns["c_scalar"])["median_ms"]
    py_med = summarize_ns(compute_ns["python_numpy_oracle"])["median_ms"]

    zonal_table = []
    for i, z in enumerate(arm_out["zones"]):
        rec = dict(z)
        rec["letter"] = meta["zones"][i]["letter"]
        rec["name"] = znames[i]
        rec["ptid"] = meta["zones"][i]["ptid"]
        zonal_table.append(rec)

    # Exact corridor Total LBMP Spread vs Congestion (-MCC) vs Losses decomposition
    cong_arr = inp["cong"]
    mcl_arr = inp["mcl"]
    pair_table = []
    nyc_west_idx = None
    longil_north_idx = None
    longil_west_idx = None
    for idx, pr in enumerate(arm_out["pairs"]):
        a_i = int(pr["zone_a"])
        b_i = int(pr["zone_b"])
        a_name = znames[a_i]
        b_name = znames[b_i]
        d_cong = cong_arr[b_i] - cong_arr[a_i]
        d_loss = mcl_arr[b_i] - mcl_arr[a_i]
        cong_sp_mean = float(np.mean(d_cong))
        loss_sp_mean = float(np.mean(d_loss))
        total_sp_mean = float(pr["mean_spread"])
        p99_cong = float(np.quantile(d_cong, 0.99, method="linear"))
        p99_loss = float(np.quantile(d_loss, 0.99, method="linear"))
        rec = dict(pr)
        rec["zone_a_name"] = a_name
        rec["zone_b_name"] = b_name
        rec["pair_label"] = f"{b_name} - {a_name}"
        rec["cong_spread_mean"] = cong_sp_mean
        rec["loss_spread_mean"] = loss_sp_mean
        rec["energy_residual_mean"] = total_sp_mean - cong_sp_mean - loss_sp_mean
        rec["cong_spread_share"] = (cong_sp_mean / total_sp_mean) if abs(total_sp_mean) > 1e-9 else 0.0
        rec["loss_spread_share"] = (loss_sp_mean / total_sp_mean) if abs(total_sp_mean) > 1e-9 else 0.0
        rec["p99_cong_spread"] = p99_cong
        rec["p99_loss_spread"] = p99_loss
        pair_table.append(rec)
        if a_name == "WEST" and b_name == "N.Y.C.":
            nyc_west_idx = idx
        if a_name == "NORTH" and b_name == "LONGIL":
            longil_north_idx = idx
        if a_name == "WEST" and b_name == "LONGIL":
            longil_west_idx = idx

    nyc_west_r168_daily = [round(float(x), 4) for x in arm_out["roll168"][nyc_west_idx, ::24]]
    longil_north_r168_daily = [round(float(x), 4) for x in arm_out["roll168"][longil_north_idx, ::24]]
    longil_west_r168_daily = [round(float(x), 4) for x in arm_out["roll168"][longil_west_idx, ::24]]

    result = {
        "schema_version": 2,
        "benchmark_protocol": {
            "warmup_reps": args.warmup,
            "measurement_reps_all_engines": args.reps,
            "interleaved_rotating_order": True,
            "pretouch_pages_before_compute_timer": True,
            "reciprocals_before_compute_timer": True,
            "neon_c_accumulators": 8,
            "arm64_accumulators": 8,
        },
        "environment": {
            "cpu_brand": cpu_brand,
            "ram_gb": round(mem_bytes / (1024 ** 3)),
            "os": f"macOS {platform.mac_ver()[0]} ({platform.machine()})",
            "clang": clang_ver,
            "python": platform.python_version(),
        },
        "dataset": {
            "relpath": "data/nyiso_2025_lmp.bin",
            "bytes": DATA_BIN.stat().st_size,
            "sha256": sha256_file(DATA_BIN),
            "n_zones": arm_out["n_zones"],
            "n_hours": arm_out["n_hours"],
            "n_pairs": arm_out["n_pairs"],
            "n_boot": arm_out["n_boot"],
            "roll168_len": arm_out["roll168_len"],
            "roll720_len": arm_out["roll720_len"],
        },
        "binaries": {
            "arm64_neon": {
                "relpath": "dist/lmpstats_arm64",
                "bytes": ARM64_BIN.stat().st_size,
                "sha256": sha256_file(ARM64_BIN),
                "cntfrq_el0_hz": freqs["arm64_neon"],
                "kernel_flags": kflags["arm64_neon"],
                "otool": count_otool_insns(ARM64_BIN),
                "oracle_check": oracle_checks["arm64_neon"],
                "compute": summarize_ns(compute_ns["arm64_neon"]),
                "total": summarize_ns(total_ns["arm64_neon"]),
                "wall": summarize_ns(wall_ns["arm64_neon"]),
            },
            "c_neon": {
                "relpath": "baselines/c/lmpstats_c_simd",
                "bytes": NEON_C_BIN.stat().st_size,
                "sha256": sha256_file(NEON_C_BIN),
                "cntfrq_el0_hz": freqs["c_neon"],
                "kernel_flags": kflags["c_neon"],
                "oracle_check": oracle_checks["c_neon"],
                "compute": summarize_ns(compute_ns["c_neon"]),
                "total": summarize_ns(total_ns["c_neon"]),
                "wall": summarize_ns(wall_ns["c_neon"]),
            },
            "c_scalar": {
                "relpath": "baselines/c/lmpstats_c",
                "bytes": SCALAR_C_BIN.stat().st_size,
                "sha256": sha256_file(SCALAR_C_BIN),
                "cntfrq_el0_hz": freqs["c_scalar"],
                "kernel_flags": kflags["c_scalar"],
                "oracle_check": oracle_checks["c_scalar"],
                "compute": summarize_ns(compute_ns["c_scalar"]),
                "total": summarize_ns(total_ns["c_scalar"]),
                "wall": summarize_ns(wall_ns["c_scalar"]),
            },
            "python_numpy_oracle": {
                "compute": summarize_ns(compute_ns["python_numpy_oracle"]),
            },
        },
        "speedups": {
            "arm64_vs_c_scalar_compute": round(c_scalar_med / arm_med, 3),
            "arm64_vs_c_neon_compute": round(c_neon_med / arm_med, 3),
            "arm64_vs_python_oracle_compute": round(py_med / arm_med, 3),
            "c_neon_vs_c_scalar_compute": round(c_scalar_med / c_neon_med, 3),
        },
        "nyiso_2025_findings": {
            "zones": zonal_table,
            "pairs": pair_table,
            "highlighted_corridors": {
                "nyc_west": pair_table[nyc_west_idx],
                "longil_west": pair_table[longil_west_idx],
                "longil_north": pair_table[longil_north_idx],
            },
            "rolling_168h_daily_std": {
                "nyc_west": nyc_west_r168_daily,
                "longil_west": longil_west_r168_daily,
                "longil_north": longil_north_r168_daily,
            },
            "block_length_sensitivity_168h": sensitivity_168,
            "bootstrap_block_alignment_24h": midnight_stats,
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"ARM64+NEON compute median : {arm_med:.3f} ms (freq={freqs['arm64_neon']} Hz, size={ARM64_BIN.stat().st_size:,} B)")
    print(f"NEON-C 8ac compute median : {c_neon_med:.3f} ms (freq={freqs['c_neon']} Hz)")
    print(f"Scalar-C   compute median : {c_scalar_med:.3f} ms (freq={freqs['c_scalar']} Hz)")
    print(f"NumPy Py   compute median : {py_med:.3f} ms (n_reps={args.reps})")
    print(f"Speedups (compute): {result['speedups']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
