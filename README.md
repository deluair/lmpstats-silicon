# lmpstats-silicon

![lmpstats-silicon header](assets/header.jpg)

A raw, Python-emitted **Apple Silicon ARM64 + NEON Mach-O** kernel (`dist/lmpstats_arm64`, **16,688 bytes**, **zero `libc` / `libm` imports**) for wholesale electricity **Locational Marginal Pricing (LMP)** analytics on primary-source **2025 NYISO** market data.

All 11 internal NYISO load zones (`A`–`K`, 8,760 DST-exact hours = 96,360 zone-hours), all `55` spatial zone-pair congestion corridors, `168`-hour (7-day) & `720`-hour (30-day) centered rolling volatility trajectories (`914,870` rolling windows), and `B = 1,000` SplitMix64 day-block bootstrap confidence intervals execute in **76.46 ms** on Apple M4 — **4.45× faster** than matched Scalar-C, **1.15× faster** than matched Clang `-O3` NEON-C, and **6.11× faster** than the independent Python/NumPy oracle, matching every single output to **`7.39e-14`** (Class A `< 1e-12`).

---

## Benchmark & NYISO 2025 Overview

![lmpstats-silicon benchmark and NYISO 2025 analysis](assets/lmpstats_benchmark.png)

*Every figure in the charts and tables below is generated directly from [`data/benchmark_results.json`](data/benchmark_results.json) (15 interleaved measurement repetitions after 2 warmup repetitions, Apple M4, 16 GB RAM, macOS 27.3.1, Apple Clang 21.0.0).*

| Implementation | Binary Size | Live `CNTFRQ_EL0` | Compute Median | Compute Min | Total Median | Wall Median | Speedup vs Scalar-C | Max Rel Err vs Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Raw ARM64+NEON** (`dist/lmpstats_arm64`) | **16,688 B** | 24,000,000 Hz | **76.46 ms** | 76.33 ms | 76.79 ms | 79.57 ms | **4.45×** | `7.39e-14` |
| **Matched NEON-C** (`clang -O3`, `arm_neon.h`) | 33,856 B | 1,000,000,000 Hz | 87.57 ms | 87.47 ms | 87.93 ms | 90.89 ms | 3.89× | `7.39e-14` |
| **Matched Scalar-C** (`-O3 -fno-tree-vectorize -fno-slp-vectorize`) | 33,800 B | 1,000,000,000 Hz | 340.45 ms | 340.12 ms | 340.89 ms | 343.67 ms | 1.00× | `1.18e-13` |
| **Python / NumPy Oracle** (`scripts/oracle.py`) | — | — | 466.82 ms | 462.80 ms | — | — | 0.73× | reference |

*Why `CNTFRQ_EL0` differs across binaries:* On Apple M4 macOS, XNU exposes the native 1 GHz architectural timer (`1,000,000,000 Hz`) to SDK-27 binaries (`clang` outputs) while virtualizing `CNTFRQ_EL0` to `24,000,000 Hz` for SDK-14 zero-dylib binaries (`LC_BUILD_VERSION` 14.0 allows omitting `LC_LOAD_DYLIB` so `otool -L` and `nm -u` are strictly empty). Each binary reads its own live `CNTFRQ_EL0` via `mrs x, cntfrq_el0` and stores it in the `LMPO` header; `scripts/benchmark.py` converts ticks to nanoseconds using overflow-safe integer division per binary.

---

## Primary-Source NYISO 2025 Data & Exact Accounting

All data is fetched directly from official **NYISO MIS Public CSV Archives** (`https://mis.nyiso.com/public/csv/`) for full calendar year **2025** (48 monthly ZIP archives, pinned with SHA-256 checksums in [`data/manifest.json`](data/manifest.json)):

1. **DAM Hourly Zonal LBMP** (`damlbmp`): All 11 internal NYISO load zones (`A`–`K`, PTIDs `61752`–`61762`), 0 imputed hours.
   - **NYISO Sign Convention:** NYISO reports `LBMP = Energy + Marginal_Cost_Losses - Marginal_Cost_Congestion`, where negative `MCC` indicates a positive congestion surcharge into a load pocket. We store sign-normalized `Congestion = -MCC_nyiso` so `LBMP = Energy + Losses + Congestion` identically across all 96,360 zone-hours (confirmed by identical `$56.27/MWh` Reference Energy across all 11 zones).
2. **Integrated Hourly Actual Zonal Load** (`palIntegrated`): Exact hourly MW/MWh load matched zone-by-zone and timestamp-by-timestamp, 0 imputed hours.
3. **BTM Solar Zonal Estimated Actuals** (`btmactualforecast` / `BTMEstimatedActual`): Exact zonal hourly behind-the-meter solar MW across all 11 zones (66 missing zone-hours out of 96,360 = `0.068%`, linearly bridged between adjacent valid hours).
4. **Real-Time Fuel Mix Wind** (`rtfuelmix`): 5-minute interval-ending actual NYCA Wind MW averaged to exact hour-beginning intervals (`(utc_sec - 1) // 3600`), 0 imputed hours.
5. **DST Preservation:** Spring-forward (`2025-03-09`, **23 hours**) and fall-back (`2025-11-02`, **25 hours**, disambiguating `01:00 EDT` vs `01:00 EST`) are aligned on exact UTC epoch hours for all **8,760** calendar-year hours.

---

## Empirical NYISO 2025 Findings

### 1. Zonal LBMP Decomposition, Regimes & Renewable Capture Rates

| Zone | TW Mean | LW Mean | LW Prem | Energy | Cong (`-MCC`) | Loss | `< $0` h | `> $100` h | `> $250` h | Solar CR `[95% CI]` | Wind CR `[95% CI]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: WEST** | $52.88 | $55.29 | +$2.41 | $56.27 | -$0.01 | -$3.38 | 0 | 660 | 14 | **0.862** `[0.817, 0.910]` | **0.982** `[0.953, 1.011]` |
| **B: GENESE** | $54.34 | $58.90 | +$4.56 | $56.27 | +$0.21 | -$2.15 | 0 | 725 | 18 | **0.869** `[0.827, 0.912]` | **0.993** `[0.964, 1.021]` |
| **C: CENTRL** | $56.27 | $61.33 | +$5.06 | $56.27 | +$0.52 | -$0.52 | **7** | 813 | 24 | **0.856** `[0.818, 0.898]` | **1.003** `[0.973, 1.030]` |
| **D: NORTH** | $56.82 | $58.45 | +$1.63 | $56.27 | +$0.47 | +$0.08 | 0 | 769 | 23 | **0.862** `[0.827, 0.900]` | **0.985** `[0.955, 1.015]` |
| **E: MHK VL** | $59.14 | $66.11 | +$6.97 | $56.27 | +$1.00 | +$1.88 | 0 | 971 | 37 | **0.854** `[0.815, 0.896]` | **1.006** `[0.976, 1.036]` |
| **F: CAPITL** | $65.15 | $72.20 | +$7.06 | $56.27 | +$6.48 | +$2.40 | 0 | 1,368 | 93 | **0.809** `[0.772, 0.850]` | **1.046** `[1.011, 1.084]` |
| **G: HUD VL** | $62.38 | $69.13 | +$6.75 | $56.27 | +$3.12 | +$2.98 | 0 | 1,243 | 44 | **0.845** `[0.807, 0.886]` | **1.030** `[0.998, 1.064]` |
| **H: MILLWD** | $63.16 | $71.45 | +$8.28 | $56.27 | +$3.50 | +$3.39 | 0 | 1,282 | 52 | **0.853** `[0.814, 0.895]` | **1.028** `[0.996, 1.061]` |
| **I: DUNWOD** | $63.42 | $69.10 | +$5.68 | $56.27 | +$3.50 | +$3.65 | 0 | 1,278 | 59 | **0.853** `[0.814, 0.895]` | **1.028** `[0.996, 1.061]` |
| **J: N.Y.C.** | $65.41 | $69.48 | +$4.07 | $56.27 | +$5.25 | +$3.89 | 0 | 1,316 | 91 | **0.862** `[0.821, 0.903]` | **1.034** `[1.001, 1.069]` |
| **K: LONGIL** | $68.87 | $75.64 | +$6.78 | $56.27 | +$8.36 | +$4.24 | 0 | 1,663 | 95 | **0.870** `[0.830, 0.914]` | **1.038** `[1.003, 1.073]` |

### 2. Highlighted Spatial Congestion Corridors (`55` Pairs Computed)

| Corridor (`P_b - P_a`) | Mean Spread `[95% Boot CI]` | Std Dev | P50 | P95 | P99 | Max | Positive % | Sign Reversal % | Max 168h Roll Vol | Max 720h Roll Vol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LONGIL − WEST** | **+$15.99** `[14.19, 17.76]` | $23.67 | $6.49 | $66.75 | $103.16 | $309.87 | 94.9% | 2.60% | $48.36 | $35.48 |
| **N.Y.C. − WEST** | **+$12.53** `[11.02, 14.22]` | $18.90 | $6.30 | $52.66 | $94.19 | $272.65 | 97.2% | 1.34% | $41.53 | $32.93 |
| **LONGIL − NORTH** | **+$12.05** `[10.38, 13.87]` | $23.73 | $3.94 | $58.95 | $106.91 | $307.66 | 91.1% | 3.73% | $54.82 | $37.42 |

- **West-to-East Congestion Gradient:** Transmission bottlenecks across Central East and the Lower Hudson Valley lift annual average prices by **+$12.53/MWh** from WEST to N.Y.C. (`97.2%` of hours positive) and **+$15.99/MWh** to LONGIL, with P99 congestion blowouts exceeding **$94–$107/MWh** during winter gas-constraint cold snaps and summer heatwaves.
- **Solar Value Deflation vs. Wind Winter Premium:** Across all 11 zones, behind-the-meter solar captures **80.9%–87.0%** of the flat baseload DAM price (`CAPITL` lowest at `0.809`), with every zone's 95% day-block bootstrap CI strictly below `1.00`. Conversely, winter-weighted NYCA wind captures **1.028–1.046** in downstate and Capital zones (above baseload parity).

---

## Raw ARM64 + NEON Kernel Architecture

[`src/lmpstats_arm64_emitter.py`](src/lmpstats_arm64_emitter.py) directly emits a standalone 64-bit Mach-O executable (`dist/lmpstats_arm64`, **16,688 bytes**, **1,502** ARM64 instructions, **129** genuine NEON `.2d`/`.16b` vector instructions across 17 mnemonics) with zero assembler/compiler toolchain dependency:

- **Zero External Symbols:** Uses direct macOS XNU `svc #0x80` syscalls (`open`, `read`, `fstat64`, `ftruncate`, `mmap`, `munmap`, `close`, `exit`) and hardware `fsqrt` — `nm -u` is empty and `otool -L` lists zero dylibs.
- **128-Byte M4 Cache-Line Rolling Variance Engine:** The dominant compute phase (exact centered `168`-hour and `720`-hour rolling spread standard deviations across all 55 pairs = `398M` element visits) pairs `O(1)` prefix-sum window means with an 8-accumulator, 16-double-per-iteration NEON `.2d` loop (`4 × ldp q` + `8 × fsub.2d` + `8 × fmla.2d`), avoiding Pandas's `~1e-11` sliding-sum cancellation drift (`2.78e-17` error vs exact `np.std`) while beating Clang `-O3` NEON-C by **1.15×**.
- **Branchless Hole-Sift Heapsort:** Quantile extraction (`P01/P05/P50/P95/P99`, rolling `P95`, bootstrap `P02.5/P97.5`) uses iterative hole-sift heapsort with branchless `csel` + `fcsel` child selection, eliminating 50/50 child-comparison branch mispredictions without recursion or worst-case `O(n^2)` inputs.
- **Hardened Input/Output & Safety Contract (Exact Exit Codes `0`–`11`):**
  - NEON `.2d` finiteness scan checks IEEE-754 exponent mask `0x7FF0000000000000` (rejecting `+NaN`, `-NaN`, `+Inf`, `-Inf` with exit code `7`) plus `fcmlt.2d` non-negativity check on load/solar/wind while preserving negative prices.
  - Output file is opened with `O_RDWR | O_CREAT` (**without `O_TRUNC`**); `(st_dev, st_ino)` aliasing is checked via `fstat64` on both open file descriptors **before `ftruncate`** (exit code `9`, zero TOCTOU race, leaves input untouched even across hardlinks/symlinks).
  - Explicit zero-load (`FLAG_ZERO_LOAD`), zero-variance (`FLAG_ZERO_VARIANCE`), and capture-rate denominator instability (`|P̄| < cap_eps`, `FLAG_UNSTABLE_SOLAR_CR` / `FLAG_UNSTABLE_WIND_CR`) bitmask guards prevent silent division blowups.

---

## Scope, Limitations & Where We Lose

1. **Zonal DAM vs. Nodal Real-Time Prices:** This dataset uses NYISO **Day-Ahead Market (DAM) Zonal LBMPs** (11 load zones), not 5-minute Real-Time (RT) nodal generator bus LMPs (~500+ buses). DAM zonal prices smooth intra-hour RT volatility and mask sub-zonal congestion pockets (e.g., NYC load-pocket load-serving buses or individual upstate wind injection nodes that experience far more negative-price hours than zonal CENTRL's 7 DAM hours).
2. **System Wind vs. Zonal Solar Matching:** `palIntegrated` load and `BTMEstimatedActual` solar are geographically matched to each of the 11 NYISO zones, whereas NYISO `rtfuelmix` reports Wind generation at the **NYCA system level** (concentrated primarily in upstate zones A–E). Evaluating system-wide wind against downstate zones J/K reflects the financial value of a NYCA wind profile settled at downstate hubs (via TCC/financial swap), not physical wind located in NYC.
3. **DST 23h/25h Boundary in Fixed-Hour Day Blocks:** Preserving the exact 23-hour spring-forward and 25-hour fall-back days (`8,760` total hours) means fixed `L = 24` moving blocks cross midnight by ±1 hour across DST transitions; calendar-day variable-length blocks would require per-day index tables.
4. **Capture-Rate Denominator Instability Near Zero Mean Price:** Capture rate `CR = P^cap / P̄` is inherently ill-conditioned when `P̄ → 0` (e.g., high-renewable negative-price regimes). Our `|P̄| < cap_eps` guard (`$1.00/MWh` default) prevents numeric blowup by zeroing `CR` and setting the zone stability flag, but analysts working in near-zero-price regimes should interpret **Capture Price (`$/MWh`)** and **Value Spread (`P^cap - P̄`)** rather than the ratio `CR`.
5. **Where Raw ARM64 Loses or Ties (Honest Engineering):**
   - **Single-Pass Memory-Bandwidth Scans:** On simple zonal sums (`tw_mean`, `lw_mean`, regime counts), the kernel is L2/DRAM bandwidth-bound; raw ARM64 offers no meaningful speedup over Clang `-O3` NEON-C (`~1.0×`). Our `1.15×` lead over NEON-C comes almost entirely from the compute-intensive 55-pair `168h`/`720h` centered rolling variance inner loop (128-byte M4 cache-line 8-accumulator scheduling) and branchless heapsort codegen.
   - **No Multithreading or AMX/GPU Offload:** Single-threaded execution keeps the binary at 16.7 KB with zero `pthread` / `libSystem` imports. For multi-year nodal datasets (`500+` nodes × `105,120` 5-min intervals), a multi-threaded C/Rust/Metal implementation distributing pairs across all M4 P-cores would trivially beat this single-core binary by `~4–8×`.
   - **Portability:** `dist/lmpstats_arm64` is Apple Silicon macOS-only (raw Mach-O + Darwin XNU syscalls). Portable cross-platform users should build [`baselines/c/lmpstats_c.c`](baselines/c/lmpstats_c.c) (`#if defined(__aarch64__)` guarded) or run [`scripts/oracle.py`](scripts/oracle.py).

---

## Reproducibility & Verification

```bash
# 1. Verify pinned NYISO 2025 dataset SHA-256 manifest (read-only default)
python3 scripts/fetch_data.py

# (Optional) Re-download all 48 monthly NYISO 2025 ZIP archives from mis.nyiso.com
python3 scripts/fetch_data.py --download

# 2. Run the full verification suite (re-emit Mach-O, codesign, nm -u, otool -tvj,
#    C baselines, Class-A <1e-12 oracle checks, exact exit codes 1..9, aliasing & edge cases)
bash scripts/verify.sh

# 3. Re-run interleaved multi-rep benchmark & regenerate charts from JSON receipt
python3 scripts/benchmark.py
python3 scripts/generate_charts.py
```

### Repository Structure

- `src/lmpstats_arm64_emitter.py` — Pure-Python AArch64+NEON assembler & standalone Mach-O packer
- `dist/lmpstats_arm64` — Emitted 16,688 B zero-libc Apple Silicon Mach-O executable
- `baselines/c/lmpstats_c.c` — Matched portable Scalar-C baseline (`-fno-tree-vectorize -fno-slp-vectorize`)
- `baselines/c/lmpstats_c_simd.c` — Matched NEON-C (`arm_neon.h`) SIMD baseline
- `scripts/fetch_data.py` — NYISO 2025 primary-source fetcher, DST aligner, and fail-closed SHA-256 verifier
- `scripts/oracle.py` — Independent NumPy Class-A (`< 1e-12`) reference oracle
- `scripts/benchmark.py` — Interleaved multi-rep harness with live `CNTFRQ_EL0` & JSON receipt
- `scripts/generate_charts.py` — Dark-mode chart & banner generator driven from `data/benchmark_results.json`
- `scripts/verify.sh` — Self-contained 7-gate verification suite
- `data/manifest.json`, `data/nyiso_2025_meta.json`, `data/nyiso_2025_lmp.bin`, `data/benchmark_results.json`
- `assets/lmpstats_benchmark.png`, `assets/header.jpg`
