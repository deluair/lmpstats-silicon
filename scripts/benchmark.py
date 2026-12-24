#!/usr/bin/env python3
"""Interleaved multi-rep benchmark harness for lmpstats-silicon.

Runs interleaved warmup + measurement repetitions across:
  1. dist/lmpstats_arm64 (raw Python-emitted ARM64+NEON Mach-O, zero libc/libm)
  2. baselines/c/lmpstats_c_simd (matched NEON-C, clang -O3)
  3. baselines/c/lmpstats_c (matched Scalar-C, clang -O3 -fno-tree-vectorize -fno-slp-vectorize)
  4. Independent Python/NumPy oracle

Records live CNTFRQ_EL0 per binary, converts ticks to nanoseconds using
overflow-safe integer arithmetic, verifies Class-A (< 1e-12) oracle agreement
for every binary, captures binary SHA-256s and otool NEON instruction counts,
and writes `data/benchmark_results.json`.
"""

import argparse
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.oracle import compare_results, compute_oracle, load_lmp1, load_lmpo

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run interleaved multi-rep benchmark and emit JSON receipt.")
    parser.add_argument("--warmup", type=int, default=2, help="Interleaved warmup reps (default 2).")
    parser.add_argument("--reps", type=int, default=15, help="Interleaved measurement reps (default 15).")
    parser.add_argument("--oracle-reps", type=int, default=5, help="Python/NumPy oracle timing reps (default 5).")
    args = parser.parse_args()

    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    znames = [z["name"] for z in meta["zones"]]

    inp = load_lmp1(DATA_BIN)
    oracle_samples_ns: list[int] = []
    ref = None
    for _ in range(args.oracle_reps):
        t0 = time.perf_counter_ns()
        ref = compute_oracle(inp)
        oracle_samples_ns.append(time.perf_counter_ns() - t0)

    targets = [
        ("arm64_neon", ARM64_BIN),
        ("c_neon", NEON_C_BIN),
        ("c_scalar", SCALAR_C_BIN),
    ]

    compute_ns: dict[str, list[int]] = {k: [] for k, _ in targets}
    total_ns: dict[str, list[int]] = {k: [] for k, _ in targets}
    wall_ns: dict[str, list[int]] = {k: [] for k, _ in targets}
    freqs: dict[str, int] = {}
    kflags: dict[str, int] = {}
    oracle_checks: dict[str, dict] = {}

    with tempfile.TemporaryDirectory(prefix="lmpstats_bench_") as tmpdir:
        tmp = Path(tmpdir)
        out_paths = {k: tmp / f"{k}.lmpo" for k, _ in targets}

        # Warmup (interleaved)
        for _ in range(args.warmup):
            for k, bpath in targets:
                subprocess.run([str(bpath), str(DATA_BIN), str(out_paths[k])], check=True)

        # Verify Class-A oracle match once per binary before timing loop
        for k, _ in targets:
            got = load_lmpo(out_paths[k])
            ok, max_err, worst = compare_results(ref, got, tol=1e-12)
            if not ok:
                raise RuntimeError(f"Oracle mismatch for {k}: max_err={max_err}, worst={worst}")
            oracle_checks[k] = {"pass": ok, "max_rel_err": max_err, "worst_field": worst}
            freqs[k] = int(got["cntfrq_el0"])
            kflags[k] = int(got["kernel_flags"])

        # Interleaved measurement reps (rotating order each rep to remove drift bias)
        for rep in range(args.reps):
            order = targets[rep % len(targets):] + targets[:rep % len(targets)]
            for k, bpath in order:
                t0 = time.perf_counter_ns()
                subprocess.run([str(bpath), str(DATA_BIN), str(out_paths[k])], check=True)
                w_ns = time.perf_counter_ns() - t0
                got = load_lmpo(out_paths[k])
                f_hz = int(got["cntfrq_el0"])
                freqs[k] = f_hz
                compute_ns[k].append(ticks_to_ns_safe(int(got["compute_ticks"]), f_hz))
                total_ns[k].append(ticks_to_ns_safe(int(got["total_ticks"]), f_hz))
                wall_ns[k].append(w_ns)

        # Grab final ARM64 output for verified economic findings & NYC-WEST rolling trajectory sample
        arm_out = load_lmpo(out_paths["arm64_neon"])

    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()

    arm_med = summarize_ns(compute_ns["arm64_neon"])["median_ms"]
    c_neon_med = summarize_ns(compute_ns["c_neon"])["median_ms"]
    c_scalar_med = summarize_ns(compute_ns["c_scalar"])["median_ms"]
    py_med = summarize_ns(oracle_samples_ns)["median_ms"]

    # Extract key NYISO economic summaries directly from verified ARM64 output
    zonal_table = []
    for i, z in enumerate(arm_out["zones"]):
        rec = dict(z)
        rec["letter"] = meta["zones"][i]["letter"]
        rec["name"] = znames[i]
        rec["ptid"] = meta["zones"][i]["ptid"]
        zonal_table.append(rec)

    pair_table = []
    nyc_west_idx = None
    longil_north_idx = None
    longil_west_idx = None
    for idx, pr in enumerate(arm_out["pairs"]):
        a_name = znames[pr["zone_a"]]
        b_name = znames[pr["zone_b"]]
        rec = dict(pr)
        rec["zone_a_name"] = a_name
        rec["zone_b_name"] = b_name
        rec["pair_label"] = f"{b_name} - {a_name}"
        pair_table.append(rec)
        if a_name == "WEST" and b_name == "N.Y.C.":
            nyc_west_idx = idx
        if a_name == "NORTH" and b_name == "LONGIL":
            longil_north_idx = idx
        if a_name == "WEST" and b_name == "LONGIL":
            longil_west_idx = idx

    # Downsample daily (every 24h) rolling 168h volatility for NYC-WEST & LONGIL-NORTH for plotting
    nyc_west_r168_daily = [round(float(x), 4) for x in arm_out["roll168"][nyc_west_idx, ::24]]
    longil_north_r168_daily = [round(float(x), 4) for x in arm_out["roll168"][longil_north_idx, ::24]]
    longil_west_r168_daily = [round(float(x), 4) for x in arm_out["roll168"][longil_west_idx, ::24]]

    result = {
        "schema_version": 1,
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
                "compute": summarize_ns(oracle_samples_ns),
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
        },
    }

    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"ARM64+NEON compute median : {arm_med:.3f} ms (freq={freqs['arm64_neon']} Hz, size={ARM64_BIN.stat().st_size:,} B)")
    print(f"NEON-C     compute median : {c_neon_med:.3f} ms (freq={freqs['c_neon']} Hz)")
    print(f"Scalar-C   compute median : {c_scalar_med:.3f} ms (freq={freqs['c_scalar']} Hz)")
    print(f"NumPy Py   compute median : {py_med:.3f} ms")
    print(f"Speedups (compute): {result['speedups']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
