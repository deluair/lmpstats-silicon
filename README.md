# lmpstats-silicon

![lmpstats-silicon header](assets/header.jpg)

A raw, Python-emitted **Apple Silicon ARM64 + NEON Mach-O** kernel (`dist/lmpstats_arm64`, **16,688 bytes**, **zero `libc` / `libm` imports**) for wholesale electricity **Locational Marginal Pricing (LMP)** analytics on primary-source **2025 NYISO** market data.

All 11 internal NYISO load zones (`A`–`K`, 8,760 DST-exact hours = 96,360 zone-hours), all `55` spatial zone-pair LBMP spread corridors, `168`-hour (7-day) & `720`-hour (30-day) centered rolling volatility trajectories (`914,870` rolling windows), and `B = 1,000` SplitMix64 moving-block bootstrap confidence intervals execute in **65.45 ms** on Apple M5 Max — **4.59× faster** than matched Scalar-C, **0.995×** vs matched 8-accumulator Clang `-O3 -mcpu=native` NEON-C (`65.45 ms` vs `65.11 ms`), and **5.66× faster** than the independent Python/NumPy oracle, matching every output to **`7.39e-14`** max bounded error (`2.58e-13` max true unfloored relative error, `4.10e-08` max absolute error; Class A `< 1e-12`).

---

## Benchmark & NYISO 2025 Overview

![lmpstats-silicon benchmark and NYISO 2025 analysis](assets/lmpstats_benchmark.png)

*Every figure in the charts and tables below is generated programmatically from [`data/benchmark_results.json`](data/benchmark_results.json) (15 interleaved measurement repetitions across ALL 4 engines after 2 interleaved warmups, Apple M5 Max, 36 GB RAM, macOS 27.3.1 (arm64), Apple clang version 21.0.0 (clang-2100.3.34.2), Python 3.13.18). All three native binaries use identical 8-accumulator (16 doubles/iter) rolling variance unrolling (for ARM64 & NEON-C), identical pre-touched scratch/staging buffers, identical pre-timer reciprocal computation, private anonymous `read()` copies, deferred `ftruncate`, and post-compute `0x7FF` finiteness guards.*

| Implementation | Binary Size | Live `CNTFRQ_EL0` | Compute Median | Compute Min | Total Median | Wall Median | Speedup vs Scalar-C | Max Bounded Err | Max True Rel Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Raw ARM64+NEON** (`dist/lmpstats_arm64`, 8-acc) | **16,688 B** | 24,000,000 Hz | **65.45 ms** | 62.54 ms | 67.17 ms | 70.48 ms | **4.59×** | `7.39e-14` | `2.58e-13` |
| **Matched NEON-C** (`clang -O3 -mcpu=native`, `arm_neon.h`, 8-acc) | 33,968 B | 1,000,000,000 Hz | 65.11 ms | 62.26 ms | 66.71 ms | 69.69 ms | 4.62× | `7.39e-14` | `2.58e-13` |
| **Matched Scalar-C** (`-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize`) | 33,928 B | 1,000,000,000 Hz | 300.69 ms | 289.37 ms | 302.34 ms | 305.42 ms | 1.00× | `1.16e-13` | `2.58e-13` |
| **Python / NumPy Oracle** (`scripts/oracle.py`, 15 reps) | — | — | 370.12 ms | 354.74 ms | — | — | 0.81× | reference | reference |

*Why `CNTFRQ_EL0` differs across binaries:* On Apple Silicon macOS, XNU exposes the native 1 GHz architectural timer (`1,000,000,000 Hz`) to current-SDK binaries (`clang` outputs) while virtualizing `CNTFRQ_EL0` to `24,000,000 Hz` for SDK-14 zero-dylib binaries (`LC_BUILD_VERSION` 14.0 allows omitting `LC_LOAD_DYLIB` so `otool -L` and `nm -u` are strictly empty). Each binary reads its own live `CNTFRQ_EL0` via `mrs x, cntfrq_el0` and stores it in the `LMPO` header; `scripts/benchmark.py` converts ticks to nanoseconds using overflow-safe integer division per binary.
*Error definitions:* **Max Bounded Err** is `max(|ref - got| / max(1, |ref|))` (Class-A `< 1e-12` gate); **Max True Rel Err** is `max(|ref - got| / |ref|)` over all non-zero reference values (unfloored). Note that the NumPy oracle shares standard float64 prefix-sum accumulation for rolling windows and bootstrap blocks; exact integer-cent arithmetic can differ by `~1e-12` on long prefix sums.

---

## Primary-Source NYISO 2025 Data & Exact Accounting

All data is fetched directly from official **NYISO MIS Public CSV Archives** (`https://mis.nyiso.com/public/csv/`) for full calendar year **2025** (48 monthly ZIP archives, pinned with exact-set SHA-256 checksums in [`data/manifest.json`](data/manifest.json)):

1. **DAM Hourly Zonal LBMP** (`damlbmp`): All 11 internal NYISO load zones (`A`–`K`, PTIDs `61752`–`61762`), 0 imputed hours.
   - **NYISO Sign Convention:** NYISO reports `LBMP = Energy + Marginal_Cost_Losses - Marginal_Cost_Congestion`, where negative `MCC` indicates a positive congestion surcharge into a load pocket. We store sign-normalized `Congestion = -MCC_nyiso` so `LBMP = Energy + Losses + Congestion` identically across all 96,360 zone-hours (confirmed by identical `$56.27/MWh` Reference Energy across all 11 zones).
2. **Integrated Hourly Actual Zonal Load** (`palIntegrated`): Exact hourly MW/MWh load matched zone-by-zone and timestamp-by-timestamp, 0 imputed hours.
3. **BTM Solar Zonal Estimated Actuals** (`btmactualforecast` / `BTMEstimatedActual`): Exact zonal hourly behind-the-meter solar MW across all 11 zones (66 missing zone-hours out of 96,360 = `0.068%`, occurring during a single 6-hour gap on May 28 across all 11 zones, filled by exact linear interpolation `v0 + ((k - lo) / (hi - lo)) * (v1 - v0)` from the original gap endpoints).
4. **Real-Time Fuel Mix Wind** (`rtfuelmix`): All `107,333` interval-ending NYCA Wind observations (including `961` hours with irregular sub-5-minute RTD corrective intervals) aggregated by **exact duration-weighted integration** across `3,600`-second hour boundaries (`8,760/8,760` full-coverage hours, 0 imputed hours).
5. **DST Preservation:** Spring-forward (`2025-03-09`, **23 hours**) and fall-back (`2025-11-02`, **25 hours**, disambiguating `01:00 EDT` vs `01:00 EST`) are aligned on exact UTC epoch hours for all **8,760** calendar-year hours.

---

## Empirical NYISO 2025 Findings

### 1. Zonal LBMP Decomposition, Regimes & Renewable Capture Rates (`L = 24h` Moving Blocks)

| Zone | TW Mean | LW Mean | LW Prem | Energy | Cong (`-MCC`) | Loss | `< $0` h | `> $100` h | `> $250` h | Solar CR `[95% CI]` | Wind CR `[95% CI]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: WEST** | $52.88 | $55.29 | +$2.41 | $56.27 | -$0.01 | -$3.38 | 0 | 660 | 14 | **0.862** `[0.817, 0.909]` | **0.982** `[0.954, 1.010]` |
| **B: GENESE** | $54.34 | $58.90 | +$4.56 | $56.27 | +$0.21 | -$2.15 | 0 | 725 | 18 | **0.868** `[0.827, 0.912]` | **0.993** `[0.964, 1.021]` |
| **C: CENTRL** | $56.27 | $61.33 | +$5.06 | $56.27 | +$0.52 | -$0.52 | **7** | 813 | 24 | **0.856** `[0.818, 0.898]` | **1.003** `[0.974, 1.031]` |
| **D: NORTH** | $56.82 | $58.45 | +$1.63 | $56.27 | +$0.47 | +$0.08 | 0 | 769 | 23 | **0.862** `[0.827, 0.900]` | **0.985** `[0.956, 1.012]` |
| **E: MHK VL** | $59.14 | $66.11 | +$6.97 | $56.27 | +$1.00 | +$1.88 | 0 | 971 | 37 | **0.854** `[0.815, 0.896]` | **1.006** `[0.976, 1.035]` |
| **F: CAPITL** | $65.15 | $72.20 | +$7.06 | $56.27 | +$6.48 | +$2.40 | 0 | 1,368 | 93 | **0.808** `[0.772, 0.850]` | **1.046** `[1.008, 1.083]` |
| **G: HUD VL** | $62.38 | $69.13 | +$6.75 | $56.27 | +$3.12 | +$2.98 | 0 | 1,243 | 44 | **0.845** `[0.807, 0.886]` | **1.030** `[0.997, 1.062]` |
| **H: MILLWD** | $63.16 | $71.45 | +$8.28 | $56.27 | +$3.50 | +$3.39 | 0 | 1,282 | 52 | **0.853** `[0.814, 0.895]` | **1.028** `[0.996, 1.062]` |
| **I: DUNWOD** | $63.42 | $69.10 | +$5.68 | $56.27 | +$3.50 | +$3.65 | 0 | 1,278 | 59 | **0.853** `[0.814, 0.895]` | **1.028** `[0.994, 1.062]` |
| **J: N.Y.C.** | $65.41 | $69.48 | +$4.07 | $56.27 | +$5.25 | +$3.89 | 0 | 1,316 | 91 | **0.862** `[0.821, 0.903]` | **1.034** `[1.000, 1.068]` |
| **K: LONGIL** | $68.87 | $75.64 | +$6.78 | $56.27 | +$8.36 | +$4.24 | 0 | 1,663 | 95 | **0.870** `[0.830, 0.914]` | **1.038** `[1.002, 1.073]` |

### 2. Highlighted Spatial LBMP Spread Corridors (`55` Pairs — Total Spread = Congestion + Losses)

Because Reference Energy is uniform across all 11 zones (`$56.27/MWh`), every inter-zonal **Total LBMP Spread** (`P_b - P_a`) decomposes cleanly into **Transmission Congestion (`-MCC_b - (-MCC_a)`)** plus **Marginal Transmission Losses (`MCL_b - MCL_a`)**. Reporting only the total spread as "congestion" overstates congestion because losses account for **35%–58%** of the mean West-to-Downstate spread:

| Corridor (`P_b - P_a`) | Total LBMP Spread `[95% Boot CI]` | Congestion (`-MCC`) | Losses (`MCL`) | P99 Total | P99 Cong Only | Positive % | Reversal % | Max 168h Vol | Max 720h Vol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LONGIL − WEST** | **+$15.99** `[14.19, 17.76]` | +$8.37 (52%) | +$7.62 (48%) | $103.16 | $85.89 | 94.9% | 2.60% | $48.36 | $35.48 |
| **N.Y.C. − WEST** | **+$12.53** `[11.02, 14.22]` | +$5.26 (42%) | +$7.27 (58%) | $94.19 | $73.96 | 97.2% | 1.34% | $41.53 | $32.93 |
| **LONGIL − NORTH** | **+$12.05** `[10.38, 13.87]` | +$7.89 (65%) | +$4.16 (35%) | $106.91 | $94.81 | 91.1% | 3.73% | $54.82 | $37.42 |

- **Congestion vs. Marginal Losses Decomposition:** From WEST to N.Y.C., the **+$12.53/MWh** annual average total LBMP spread splits into **+$5.26/MWh (42%) congestion** and **+$7.27/MWh (58%) marginal losses** (P99 total `$94.19` vs. P99 congestion-only `$73.96`). From WEST to LONGIL, the **+$15.99/MWh** total spread splits into **+$8.37/MWh (52%) congestion** + **+$7.62/MWh (48%) losses** (P99 total `$103.16` vs. P99 congestion-only `$85.89`). From NORTH to LONGIL, congestion drives **65%** (+$7.89) and losses **35%** (+$4.16; P99 total `$106.91` vs. P99 congestion-only `$94.81`).
- **Solar Value Deflation vs. Block-Length-Sensitive Wind Point Estimates:** Across all 11 zones, behind-the-meter solar captures **80.8%–87.0%** of flat baseload DAM prices (`CAPITL` lowest at `0.808`, `LONGIL` highest at `0.870`), with **all 11 zones strictly below `1.00`** under both `L = 24h` and `L = 168h` weekly block bootstrap CIs (`11/11` below `1.00` at `L = 168h`). For NYCA wind, point estimates in Capital/downstate zones F–K sit at **1.028–1.046**, **but statistical separation above `1.00` is sensitive to block length**: under `L = 24h`, zones `G, H, I` already include `1.00`, and widening to `L = 168h` (weekly blocks capturing multi-day weather/gas persistence) widens **all 6/6 F–K intervals** to include `1.00` (e.g., `CAPITL`: `[0.992, 1.099]`; `N.Y.C.`: `[0.987, 1.078]`).

---

## Raw ARM64 + NEON Kernel Architecture

[`src/lmpstats_arm64_emitter.py`](src/lmpstats_arm64_emitter.py) directly emits a standalone 64-bit Mach-O executable (`dist/lmpstats_arm64`, **16,688 bytes**, **1,772** ARM64 instructions, **145** genuine NEON `.2d`/`.16b` vector instructions across 17 mnemonics) with zero assembler/compiler toolchain dependency:

- **Zero External Symbols:** Uses direct macOS XNU `svc #0x80` syscalls (`open`, `read`, `fstat64`, `ftruncate`, `mmap`, `munmap`, `close`, `exit`) and hardware `fsqrt` — `nm -u` is empty and `otool -L` lists zero dylibs.
- **8-Accumulator (16 Doubles/Iter) NEON Rolling Variance Engine:** The dominant compute phase (exact centered `168`-hour and `720`-hour rolling spread standard deviations across all 55 pairs = `398M` element visits) pairs `O(1)` prefix-sum window means with an 8-accumulator NEON `.2d` loop (`4 × ldp q` + `8 × fsub.2d` + `8 × fmla.2d`, peeling the initial 16-double chunk with `fmul.2d`, post-indexed pointer streaming, and branchless `fmax`), matching Clang `-O3 -mcpu=native` 8-accumulator NEON-C at **0.995×** and beating Scalar-C by **4.59×**.
- **Iterative Hole-Sift Heapsort:** Quantile extraction (`P01/P05/P50/P95/P99`, rolling `P95`, bootstrap `P02.5/P97.5`) uses iterative hole-sift heapsort with `csel` + `fcsel` child selection (matching what Clang `-O3` emits for the C baselines), guaranteeing `O(n log n)` worst-case runtime with zero recursion.
- **Hardened Input/Output & Safety Contract (Exact Exit Codes `0`–`11`):**
  - **Private Anonymous Read Copy:** Rejects non-regular inputs (`!S_ISREG`, exit `6`), reads the entire payload via an `EINTR`-safe `read()` loop into private `MAP_PRIVATE | MAP_ANON` memory, and probes 1 extra byte for concurrent file growth (eliminating TOCTOU races and `SIGBUS`).
  - **Input & Post-Compute Output `0x7FF` Finiteness Guards:** NEON `.2d` exponent-mask (`0x7FF0000000000000`) scan rejects `NaN`/`±Inf` in all inputs plus negative load/solar/wind (exit `7`), AND scans **every final output scalar and rolling array** after compute before touching `out_fd` (exit `11` on any overflow-induced `NaN`/`Inf`, e.g., finite `1e100` LBMP kurtosis overflow, leaving any pre-existing output file untouched).
  - **Deferred `ftruncate`, Aliasing Guard & Checked Cleanup:** Opens output with `O_RDWR | O_CREAT` (**no `O_TRUNC`**), checks `(st_dev, st_ino)` aliasing before closing `in_fd` (exit `9`), rejects non-regular outputs (exit `10`), stages outputs in anonymous memory, defers `ftruncate(out_fd)` until AFTER scratch allocation, compute, and output finiteness succeed, and checks EVERY `munmap`/`close` return code (exit `10` on failure).
  - **Bootstrap & Domain Bitmask Guards:** Zero-load (`FLAG_ZERO_LOAD`), near-zero mean (`|P̄| < cap_eps`), zero-variance (`FLAG_ZERO_VARIANCE`), and undefined replicate exclusion (excluding replicates with `|P̄_b| < cap_eps` or zero generation from bootstrap percentiles instead of injecting zeros, setting `FLAG_PARTIAL_BOOT_SOLAR` / `FLAG_PARTIAL_BOOT_WIND` if any replicate is excluded).

---

## Scope, Limitations & Where We Lose

1. **Zonal DAM vs. Nodal Real-Time Prices:** This dataset uses NYISO **Day-Ahead Market (DAM) Zonal LBMPs** (11 load zones), not 5-minute Real-Time (RT) nodal generator bus LMPs (~500+ buses). DAM zonal prices smooth intra-hour RT volatility and mask sub-zonal congestion pockets.
2. **System Wind vs. Zonal Solar Matching:** `palIntegrated` load and `BTMEstimatedActual` solar are geographically matched to each of the 11 NYISO zones, whereas NYISO `rtfuelmix` reports Wind generation at the **NYCA system level** (concentrated upstate). Evaluating system-wide wind against downstate zones J/K reflects the financial value of a NYCA wind profile settled at downstate hubs, not physical wind located in NYC.
3. **Moving-Block Bootstrap Alignment & Persistence:** Fixed `L = 24` moving blocks begin at arbitrary hours (`0 .. T - L`), not midnight-aligned calendar days (`15,464` of `365,000` sampled blocks = `4.24%` start at local midnight) and cross the 23h/25h DST days by ±1 hour. Moreover, `L = 24h` ignores multi-day cold-snap and heatwave persistence; as shown above, widening to `L = 168h` causes all six Capital/downstate wind CIs to span `1.00`, whereas solar CR `< 1.00` remains robust across all 11 zones.
4. **Capture-Rate Denominator Instability Near Zero Mean Price:** Capture rate `CR = P^cap / P̄` is ill-conditioned when `P̄ → 0`. Our `|P̄| < cap_eps` guard (`$1.00/MWh` default) prevents numeric blowup, but analysts in near-zero-price regimes should interpret **Capture Price (`$/MWh`)** and **Value Spread (`P^cap - P̄`)**.
5. **Where Raw ARM64 Ties or Loses (Honest Engineering):**
   - **Matched 8-Accumulator Clang `-O3 -mcpu=native` NEON-C:** Once Clang `-O3 -mcpu=native` NEON-C is given the exact same 8-accumulator (16 doubles/iter) unrolling, identical pre-touched buffers, and identical timer boundaries, raw ARM64 and Clang `-O3 -mcpu=native` NEON-C run at virtual parity (**65.45 ms vs. 65.11 ms**, **0.995×**). The earlier `1.15×` gap came from comparing 8 accumulators in ARM64 against 4 accumulators in NEON-C. What raw ARM64 delivers here is **Clang-`-O3 -mcpu=native` parity in a 16,688-byte zero-libc, zero-toolchain Mach-O executable**.
   - **No Multithreading or AMX/GPU Offload:** Single-threaded execution keeps the binary at ~16.7 KB with zero `pthread` / `libSystem` imports. For multi-year nodal datasets (`500+` nodes × `105,120` 5-min intervals), a multi-threaded C/Rust/Metal implementation distributing pairs across all P-cores would trivially beat this single-core binary.
   - **Portability:** `dist/lmpstats_arm64` is Apple Silicon macOS-only (raw Mach-O + Darwin XNU syscalls). Portable cross-platform users should build [`baselines/c/lmpstats_c.c`](baselines/c/lmpstats_c.c) (`#if defined(__aarch64__)` guarded) or run [`scripts/oracle.py`](scripts/oracle.py).

---

## Reproducibility & Verification

```bash
# 1. Verify pinned NYISO 2025 dataset exact-set SHA-256 manifest (read-only default)
python3 scripts/fetch_data.py --verify
# (On a fresh clone without gitignored data/raw/, add --derived-only)

# (Optional) Re-download all 48 monthly NYISO 2025 ZIP archives or rebuild from local ZIPs
python3 scripts/fetch_data.py --download
python3 scripts/fetch_data.py --rebuild

# 2. Run the full verification suite (tests shipped binaries first without mutating them,
#    verifies reproducible rebuild, codesign, nm -u, otool -L, operand-aware otool -tvj,
#    Class-A <1e-12 oracle checks, pytest suite covering exit codes 0..11, receipts & hygiene)
bash scripts/verify.sh
python3 -m pytest -v

# 3. Re-run 15-rep interleaved benchmark across all 4 engines, regenerate charts & README
python3 scripts/benchmark.py
python3 scripts/generate_charts.py
python3 scripts/render_readme.py
```

### Repository Structure

- `src/lmpstats_arm64_emitter.py` — Pure-Python AArch64+NEON assembler & standalone Mach-O packer
- `dist/lmpstats_arm64` — Emitted 16,688 B zero-libc Apple Silicon Mach-O executable
- `baselines/c/lmpstats_c.c` — Matched portable Scalar-C baseline (`-fno-tree-vectorize -fno-slp-vectorize`)
- `baselines/c/lmpstats_c_simd.c` — Matched 8-accumulator NEON-C (`arm_neon.h`) SIMD baseline
- `scripts/fetch_data.py` — NYISO 2025 primary-source fetcher, DST aligner, linear solar / duration-weighted wind builder, and fail-closed exact-set SHA-256 verifier
- `scripts/oracle.py` — Independent NumPy Class-A (`< 1e-12`) reference oracle
- `scripts/benchmark.py` — 15-rep interleaved 4-engine benchmark harness with live `CNTFRQ_EL0` & JSON receipt
- `scripts/generate_charts.py` — Dark-mode chart & banner generator driven from `data/benchmark_results.json`
- `scripts/render_readme.py` — Programmatic `README.md` renderer driven from `data/benchmark_results.json`
- `scripts/verify.sh` — Self-contained read-only verification suite (tests shipped bytes first, zero self-exemption hygiene gate)
- `tests/test_lmpstats.py` — Comprehensive pytest suite (exit codes `0..11`, `1e100` overflow, negative solar, odd `T`/`B`/`B=0`, operand-aware disassembly, manifest fail-closed, README-vs-JSON sync, hygiene)
- `data/manifest.json`, `data/nyiso_2025_meta.json`, `data/nyiso_2025_lmp.bin`, `data/benchmark_results.json`
- `assets/lmpstats_benchmark.png`, `assets/header.jpg`

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (lmpstats-silicon):** **No for general production (`1.00×`, statistical tie vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Exact tie (0.995×, 65.45 vs 65.11 ms) once 8-accumulator NEON reduction is matched in C; Rust/C gets 100% of the 4.59× SIMD speedup cleanly. Virtually all of the speedup over scalar C (`4.59×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,688 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3 -mcpu=native` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`NYISO 2025 Wholesale LMP Congestion/Loss Analytics`) | **`65.45 ms`** (`1.00×`) | `65.11 ms` (**`1.00×`**) | `300.69 ms` (`4.59×`) | 370.12 ms (`5.7×` vs Python NumPy) |
| **Binary Footprint & Imports** | **`16,688 B`**, `190` NEON/Q ops, **`0` libc/libm imports** | `33,968 B` (`clang`/LLVM; same backend as `rustc`) | `33,928 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Field | Value |
| :--- | :--- |
| **Host / Compiler** | Apple M5 Max (36 GB RAM, macOS 27.3.1 (arm64)); `Apple clang version 21.0.0 (clang-2100.3.34.2)` (`-O3 -mcpu=native -std=c11`, strict IEEE-754) |
| **`arm64_ms`** | **`65.4499 ms`** (`65.45 ms` compute median, min `62.54 ms`, 15 interleaved reps, live `CNTVCT_EL0`) |
| **`fair_c_ms`** | **`65.1126 ms`** (`65.11 ms` compute median, min `62.26 ms`, matched 8-acc NEON-C) |
| **`live_ratio`** | **`0.995×`** (`fair_c_ms / arm64_ms`; `4.59×` vs Scalar-C, `5.66×` vs NumPy oracle) |
| **`prior_ratio`** | `0.996×` (`68.18 ms / 68.42 ms` pre-audit Apple M5 Max run; both binaries sped up `~4.5%` symmetrically) |
| **`handicap_fixed`** | **Symmetric:** ARM64 replaced 28 `eor.16b` non-zeroing stalls with `movi.2d #0`, converted 2-branch loops in `heapsort_f64` (`hs_sift1`/`hs_sift2` + parallel left/right child index) & `boot_k_rng` to bottom-tested single back-edges, and moved cold `roll_zero_tail8` out-of-line; C-SIMD & Scalar-C added C11 `restrict`, `cval` local in `heapsort_f64` (enabling `fcsel` without redundant reload), and symmetric first-16-double `vmulq_f64` peel in `compute_rolling_std_neon` |
| **`c_ffast_math_check`** | **PASS** — zero `-ffast-math` / `-Ofast` / `-fassociative-math` / `-ffinite-math-only` flags anywhere; strict IEEE-754 FP64 parity (`7.39e-14` max bounded err, `2.58e-13` max true rel err; Class-A `< 1e-12`) |
| **`verdict`** | **STATISTICAL TIE (`0.995×` vs matched 8-acc NEON-C)** — 100% verified on Apple M5 Max (`scripts/verify.sh` 6/6 gates PASS, 14/14 pytest PASS); `16,688 B` zero-libc Mach-O matches LLVM `-O3 -mcpu=native` NEON-C at parity |
