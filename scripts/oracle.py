#!/usr/bin/env python3
"""Independent Python/NumPy reference oracle for wholesale electricity LMP analytics.

Reads an LMP1 binary file, independently computes every zonal LMP decomposition,
regime frequency, quantile, renewable capture price/rate, 55-pair spatial LBMP
spread matrix, 168h & 720h rolling volatility trajectory, and SplitMix64
moving-block bootstrap CI using NumPy, and compares an LMPO binary to `< 1e-12`
while reporting bounded error, true unfloored relative error, and absolute error.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

MAGIC_IN = b"LMP1"
MAGIC_OUT = b"LMPO"

FLAG_ZERO_LOAD = 1 << 0
FLAG_NEAR_ZERO_MEAN = 1 << 1
FLAG_ZERO_SOLAR = 1 << 2
FLAG_ZERO_WIND = 1 << 3
FLAG_UNSTABLE_SOLAR_CR = 1 << 4
FLAG_UNSTABLE_WIND_CR = 1 << 5
FLAG_ZERO_VARIANCE = 1 << 6
FLAG_PARTIAL_BOOT_SOLAR = 1 << 7
FLAG_PARTIAL_BOOT_WIND = 1 << 8

ZONE_STRUCT = "<27d4Qd"  # 32 * 8 = 256 bytes
PAIR_STRUCT = "<2Q18d"   # 20 * 8 = 160 bytes
OUT_HDR_STRUCT = "<4s7I4Q"  # 64 bytes

ZONE_FIELD_NAMES = [
    "tw_mean", "lw_mean", "lw_premium",
    "energy_mean", "cong_mean", "loss_mean",
    "energy_share", "cong_share", "loss_share",
    "std_dev", "skewness", "excess_kurtosis",
    "min_price", "max_price",
    "p01", "p05", "p50", "p95", "p99",
    "solar_cap_price", "solar_cap_rate", "solar_cr_ci_lo", "solar_cr_ci_hi",
    "wind_cap_price", "wind_cap_rate", "wind_cr_ci_lo", "wind_cr_ci_hi",
    "neg_hours", "scarcity1_hours", "scarcity2_hours", "zone_flags",
    "total_load_mwh",
]

PAIR_FIELD_NAMES = [
    "zone_a", "zone_b",
    "mean_spread", "spread_std", "min_spread", "max_spread",
    "p05_spread", "p50_spread", "p95_spread", "p99_spread",
    "pos_frac", "reversal_freq",
    "mean_ci_lo", "mean_ci_hi",
    "roll168_mean", "roll168_max", "roll168_p95",
    "roll720_mean", "roll720_max", "roll720_p95",
]


def load_lmp1(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError("Input file < 64 bytes")
    magic, ver, Z, T, B, L, seed, t1, t2, eps, flags = struct.unpack_from("<4sIIIIIQdddQ", raw, 0)
    if magic != MAGIC_IN or ver != 1 or flags != 0:
        raise ValueError(f"Bad header: magic={magic!r}, ver={ver}, flags={flags}")
    expected = 64 + (5 * Z + 1) * T * 8
    if len(raw) != expected:
        raise ValueError(f"Size mismatch: got {len(raw)}, expected {expected}")
    arr = np.frombuffer(raw, dtype="<f8", offset=64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite value in LMP1 payload")
    zt = Z * T
    lbmp = arr[0:zt].reshape(Z, T).copy()
    mcl = arr[zt:2 * zt].reshape(Z, T).copy()
    cong = arr[2 * zt:3 * zt].reshape(Z, T).copy()
    load = arr[3 * zt:4 * zt].reshape(Z, T).copy()
    solar = arr[4 * zt:5 * zt].reshape(Z, T).copy()
    wind = arr[5 * zt:5 * zt + T].copy()
    return {
        "n_zones": Z, "n_hours": T, "n_boot": B, "block_len": L, "seed": seed,
        "scarcity_t1": t1, "scarcity_t2": t2, "cap_eps": eps,
        "lbmp": lbmp, "mcl": mcl, "cong": cong, "load": load, "solar": solar, "wind": wind,
    }


def splitmix64_indices(seed: int, n_boot: int, k_blocks: int, mod_m: int) -> np.ndarray:
    mask64 = (1 << 64) - 1
    state = seed & mask64
    out = np.empty((n_boot, k_blocks), dtype=np.int64)
    for b in range(n_boot):
        for k in range(k_blocks):
            state = (state + 0x9E3779B97F4A7C15) & mask64
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
            z = (z ^ (z >> 31)) & mask64
            out[b, k] = z % mod_m
    return out


def compute_oracle(inp: dict) -> dict:
    Z = inp["n_zones"]
    T = inp["n_hours"]
    B = inp["n_boot"]
    L = inp["block_len"]
    seed = inp["seed"]
    t1 = inp["scarcity_t1"]
    t2 = inp["scarcity_t2"]
    eps = inp["cap_eps"]
    lbmp = inp["lbmp"]
    mcl = inp["mcl"]
    cong = inp["cong"]
    load = inp["load"]
    solar = inp["solar"]
    wind = inp["wind"]

    P_pairs = Z * (Z - 1) // 2
    roll168_len = (T - 168 + 1) if T >= 168 else 0
    roll720_len = (T - 720 + 1) if T >= 720 else 0

    # Moving-block bootstrap (shared resample across zones & pairs per replicate)
    # Excludes undefined replicate capture rates (|P_bar_b| < cap_eps or zero gen)
    # rather than injecting zeros into the percentile sample.
    M = T - L + 1
    K = T // L
    if B > 0:
        idx = splitmix64_indices(seed, B, K, M)

        def block_sums_2d(mat: np.ndarray) -> np.ndarray:
            pref = np.zeros((Z, T + 1), dtype=np.float64)
            np.cumsum(mat, axis=1, out=pref[:, 1:])
            return pref[:, L:] - pref[:, :-L]

        blk_P = block_sums_2d(lbmp)
        blk_S = block_sums_2d(solar)
        blk_SP = block_sums_2d(solar * lbmp)
        blk_WP = block_sums_2d(lbmp * wind[None, :])
        pref_W = np.zeros(T + 1, dtype=np.float64)
        np.cumsum(wind, out=pref_W[1:])
        blk_W = pref_W[L:] - pref_W[:-L]

        denom_hours = float(K * L)
        boot_mean_P = np.empty((Z, B), dtype=np.float64)
        boot_solar_cr_valid: list[np.ndarray] = []
        boot_wind_cr_valid: list[np.ndarray] = []

        sum_W_b = blk_W[idx].sum(axis=1)  # shape (B,)
        for z in range(Z):
            sum_P_b = blk_P[z][idx].sum(axis=1)
            sum_S_b = blk_S[z][idx].sum(axis=1)
            sum_SP_b = blk_SP[z][idx].sum(axis=1)
            sum_WP_b = blk_WP[z][idx].sum(axis=1)
            mean_P_b = sum_P_b / denom_hours
            boot_mean_P[z] = mean_P_b
            valid_mean = np.abs(mean_P_b) >= eps

            mask_s = valid_mean & (sum_S_b > 0.0)
            boot_solar_cr_valid.append((sum_SP_b[mask_s] / sum_S_b[mask_s]) / mean_P_b[mask_s])

            mask_w = valid_mean & (sum_W_b > 0.0)
            boot_wind_cr_valid.append((sum_WP_b[mask_w] / sum_W_b[mask_w]) / mean_P_b[mask_w])
    else:
        boot_mean_P = None
        boot_solar_cr_valid = []
        boot_wind_cr_valid = []

    zones_out = []
    sum_W = float(np.sum(wind))
    for z in range(Z):
        p = lbmp[z]
        l_comp = mcl[z]
        c_comp = cong[z]
        e_comp = p - l_comp - c_comp
        q = load[z]
        s = solar[z]

        tw_mean = float(np.mean(p))
        total_load = float(np.sum(q))
        zflags = 0

        if total_load > 0.0:
            lw_mean = float(np.sum(q * p) / total_load)
        else:
            lw_mean = 0.0
            zflags |= FLAG_ZERO_LOAD
        lw_premium = lw_mean - tw_mean

        energy_mean = float(np.mean(e_comp))
        cong_mean = float(np.mean(c_comp))
        loss_mean = float(np.mean(l_comp))

        if abs(tw_mean) >= eps:
            energy_share = energy_mean / tw_mean
            cong_share = cong_mean / tw_mean
            loss_share = loss_mean / tw_mean
        else:
            energy_share = cong_share = loss_share = 0.0
            zflags |= FLAG_NEAR_ZERO_MEAN

        diff = p - tw_mean
        d2 = diff * diff
        sum_d2 = float(np.sum(d2))
        m2 = sum_d2 / T
        std_dev = math.sqrt(sum_d2 / (T - 1))
        if m2 > 0.0:
            m3 = float(np.sum(d2 * diff)) / T
            m4 = float(np.sum(d2 * d2)) / T
            skewness = m3 / (m2 * math.sqrt(m2))
            excess_kurtosis = m4 / (m2 * m2) - 3.0
        else:
            skewness = 0.0
            excess_kurtosis = 0.0
            zflags |= FLAG_ZERO_VARIANCE

        min_price = float(np.min(p))
        max_price = float(np.max(p))
        p01, p05, p50, p95, p99 = [float(x) for x in np.quantile(p, [0.01, 0.05, 0.50, 0.95, 0.99], method="linear")]

        sum_S = float(np.sum(s))
        if sum_S > 0.0:
            solar_cap_price = float(np.sum(s * p) / sum_S)
        else:
            solar_cap_price = 0.0
            zflags |= FLAG_ZERO_SOLAR
        if sum_S > 0.0 and abs(tw_mean) >= eps:
            solar_cap_rate = solar_cap_price / tw_mean
        else:
            solar_cap_rate = 0.0
            zflags |= FLAG_UNSTABLE_SOLAR_CR

        if sum_W > 0.0:
            wind_cap_price = float(np.sum(wind * p) / sum_W)
        else:
            wind_cap_price = 0.0
            zflags |= FLAG_ZERO_WIND
        if sum_W > 0.0 and abs(tw_mean) >= eps:
            wind_cap_rate = wind_cap_price / tw_mean
        else:
            wind_cap_rate = 0.0
            zflags |= FLAG_UNSTABLE_WIND_CR

        if B > 0:
            vs = boot_solar_cr_valid[z]
            if vs.size > 0:
                solar_cr_ci_lo, solar_cr_ci_hi = [float(x) for x in np.quantile(vs, [0.025, 0.975], method="linear")]
                if vs.size < B:
                    zflags |= FLAG_PARTIAL_BOOT_SOLAR
            else:
                solar_cr_ci_lo = solar_cr_ci_hi = 0.0
                zflags |= FLAG_UNSTABLE_SOLAR_CR

            vw = boot_wind_cr_valid[z]
            if vw.size > 0:
                wind_cr_ci_lo, wind_cr_ci_hi = [float(x) for x in np.quantile(vw, [0.025, 0.975], method="linear")]
                if vw.size < B:
                    zflags |= FLAG_PARTIAL_BOOT_WIND
            else:
                wind_cr_ci_lo = wind_cr_ci_hi = 0.0
                zflags |= FLAG_UNSTABLE_WIND_CR
        else:
            solar_cr_ci_lo = solar_cr_ci_hi = solar_cap_rate
            wind_cr_ci_lo = wind_cr_ci_hi = wind_cap_rate

        neg_hours = int(np.sum(p < 0.0))
        scarcity1_hours = int(np.sum(p > t1))
        scarcity2_hours = int(np.sum(p > t2))

        zones_out.append({
            "tw_mean": tw_mean, "lw_mean": lw_mean, "lw_premium": lw_premium,
            "energy_mean": energy_mean, "cong_mean": cong_mean, "loss_mean": loss_mean,
            "energy_share": energy_share, "cong_share": cong_share, "loss_share": loss_share,
            "std_dev": std_dev, "skewness": skewness, "excess_kurtosis": excess_kurtosis,
            "min_price": min_price, "max_price": max_price,
            "p01": p01, "p05": p05, "p50": p50, "p95": p95, "p99": p99,
            "solar_cap_price": solar_cap_price, "solar_cap_rate": solar_cap_rate,
            "solar_cr_ci_lo": solar_cr_ci_lo, "solar_cr_ci_hi": solar_cr_ci_hi,
            "wind_cap_price": wind_cap_price, "wind_cap_rate": wind_cap_rate,
            "wind_cr_ci_lo": wind_cr_ci_lo, "wind_cr_ci_hi": wind_cr_ci_hi,
            "neg_hours": neg_hours, "scarcity1_hours": scarcity1_hours,
            "scarcity2_hours": scarcity2_hours, "zone_flags": zflags,
            "total_load_mwh": total_load,
        })

    pairs_out = []
    roll168_all = np.empty((P_pairs, roll168_len), dtype=np.float64)
    roll720_all = np.empty((P_pairs, roll720_len), dtype=np.float64)
    p_idx = 0
    for a in range(Z - 1):
        for b_z in range(a + 1, Z):
            d = lbmp[b_z] - lbmp[a]
            mean_sp = float(np.mean(d))
            std_sp = float(np.std(d, ddof=1))
            min_sp = float(np.min(d))
            max_sp = float(np.max(d))
            p05_sp, p50_sp, p95_sp, p99_sp = [float(x) for x in np.quantile(d, [0.05, 0.50, 0.95, 0.99], method="linear")]
            pos_frac = float(np.sum(d > 0.0)) / T
            rev = np.sum(((d[1:] > 0.0) & (d[:-1] < 0.0)) | ((d[1:] < 0.0) & (d[:-1] > 0.0)))
            reversal_freq = float(rev) / (T - 1)

            if B > 0:
                sp_boot = boot_mean_P[b_z] - boot_mean_P[a]
                ci_lo, ci_hi = [float(x) for x in np.quantile(sp_boot, [0.025, 0.975], method="linear")]
            else:
                ci_lo = ci_hi = mean_sp

            if roll168_len > 0:
                w168 = np.lib.stride_tricks.sliding_window_view(d, 168)
                r168 = np.std(w168, axis=1, ddof=1)
                roll168_all[p_idx] = r168
                r168_mean = float(np.mean(r168))
                r168_max = float(np.max(r168))
                r168_p95 = float(np.quantile(r168, 0.95, method="linear"))
            else:
                r168_mean = r168_max = r168_p95 = 0.0

            if roll720_len > 0:
                w720 = np.lib.stride_tricks.sliding_window_view(d, 720)
                r720 = np.std(w720, axis=1, ddof=1)
                roll720_all[p_idx] = r720
                r720_mean = float(np.mean(r720))
                r720_max = float(np.max(r720))
                r720_p95 = float(np.quantile(r720, 0.95, method="linear"))
            else:
                r720_mean = r720_max = r720_p95 = 0.0

            pairs_out.append({
                "zone_a": a, "zone_b": b_z,
                "mean_spread": mean_sp, "spread_std": std_sp,
                "min_spread": min_sp, "max_spread": max_sp,
                "p05_spread": p05_sp, "p50_spread": p50_sp,
                "p95_spread": p95_sp, "p99_spread": p99_sp,
                "pos_frac": pos_frac, "reversal_freq": reversal_freq,
                "mean_ci_lo": ci_lo, "mean_ci_hi": ci_hi,
                "roll168_mean": r168_mean, "roll168_max": r168_max, "roll168_p95": r168_p95,
                "roll720_mean": r720_mean, "roll720_max": r720_max, "roll720_p95": r720_p95,
            })
            p_idx += 1

    return {
        "n_zones": Z, "n_hours": T, "n_pairs": P_pairs, "n_boot": B,
        "roll168_len": roll168_len, "roll720_len": roll720_len,
        "zones": zones_out, "pairs": pairs_out,
        "roll168": roll168_all, "roll720": roll720_all,
    }


def load_lmpo(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError("LMPO file < 64 bytes")
    magic, ver, Z, T, P, B, r168_len, r720_len, freq, comp_ticks, tot_ticks, kflags = struct.unpack_from(
        OUT_HDR_STRUCT, raw, 0
    )
    if magic != MAGIC_OUT or ver != 1:
        raise ValueError(f"Bad LMPO header: magic={magic!r}, ver={ver}")
    off = 64
    zones = []
    for _ in range(Z):
        vals = struct.unpack_from(ZONE_STRUCT, raw, off)
        zones.append(dict(zip(ZONE_FIELD_NAMES, vals)))
        off += 256
    pairs = []
    for _ in range(P):
        vals = struct.unpack_from(PAIR_STRUCT, raw, off)
        pairs.append(dict(zip(PAIR_FIELD_NAMES, vals)))
        off += 160
    r168_cnt = P * r168_len
    r720_cnt = P * r720_len
    expected = off + (r168_cnt + r720_cnt) * 8
    if len(raw) != expected:
        raise ValueError(f"LMPO size mismatch: got {len(raw)}, expected {expected}")
    roll168 = np.frombuffer(raw, dtype="<f8", count=r168_cnt, offset=off).reshape(P, r168_len).copy()
    off += r168_cnt * 8
    roll720 = np.frombuffer(raw, dtype="<f8", count=r720_cnt, offset=off).reshape(P, r720_len).copy()
    return {
        "n_zones": Z, "n_hours": T, "n_pairs": P, "n_boot": B,
        "roll168_len": r168_len, "roll720_len": r720_len,
        "cntfrq_el0": freq, "compute_ticks": comp_ticks, "total_ticks": tot_ticks,
        "kernel_flags": kflags,
        "zones": zones, "pairs": pairs,
        "roll168": roll168, "roll720": roll720,
    }


def compare_results_detailed(ref: dict, got: dict, tol: float = 1e-12) -> dict:
    """Compare LMPO output against NumPy oracle, reporting bounded, true unfloored relative, and absolute error."""
    max_bounded = 0.0
    worst_bounded = ""
    max_true_rel = 0.0
    worst_true_rel = ""
    max_abs = 0.0
    worst_abs = ""

    def fail(msg: str) -> dict:
        return {
            "pass": False,
            "max_bounded_err": float("inf"),
            "worst_bounded_field": msg,
            "max_true_rel_err": float("inf"),
            "worst_true_rel_field": msg,
            "max_abs_err": float("inf"),
            "worst_abs_field": msg,
        }

    for key in ("n_zones", "n_hours", "n_pairs", "n_boot", "roll168_len", "roll720_len"):
        if ref[key] != got[key]:
            return fail(f"header mismatch {key}: ref={ref[key]} got={got[key]}")

    def update_scalar(label: str, rv: float, gv: float) -> str | None:
        nonlocal max_bounded, worst_bounded, max_true_rel, worst_true_rel, max_abs, worst_abs
        if not math.isfinite(rv) or not math.isfinite(gv):
            return f"{label} non-finite: ref={rv} got={gv}"
        ae = abs(rv - gv)
        be = ae / max(1.0, abs(rv))
        if be > max_bounded:
            max_bounded = be
            worst_bounded = f"{label} (ref={rv:.15g}, got={gv:.15g})"
        if ae > max_abs:
            max_abs = ae
            worst_abs = f"{label} (ref={rv:.15g}, got={gv:.15g})"
        if abs(rv) > 0.0:
            re_val = ae / abs(rv)
            if re_val > max_true_rel:
                max_true_rel = re_val
                worst_true_rel = f"{label} (ref={rv:.15g}, got={gv:.15g})"
        return None

    int_zone_fields = {"neg_hours", "scarcity1_hours", "scarcity2_hours", "zone_flags"}
    for z, (rz, gz) in enumerate(zip(ref["zones"], got["zones"])):
        for k in ZONE_FIELD_NAMES:
            if k in int_zone_fields:
                if rz[k] != gz[k]:
                    return fail(f"zone[{z}].{k}: ref={rz[k]} got={gz[k]}")
            else:
                err_msg = update_scalar(f"zone[{z}].{k}", rz[k], gz[k])
                if err_msg:
                    return fail(err_msg)

    int_pair_fields = {"zone_a", "zone_b"}
    for p, (rp, gp) in enumerate(zip(ref["pairs"], got["pairs"])):
        for k in PAIR_FIELD_NAMES:
            if k in int_pair_fields:
                if rp[k] != gp[k]:
                    return fail(f"pair[{p}].{k}: ref={rp[k]} got={gp[k]}")
            else:
                err_msg = update_scalar(f"pair[{p}].{k}", rp[k], gp[k])
                if err_msg:
                    return fail(err_msg)

    for name in ("roll168", "roll720"):
        r_arr = ref[name]
        g_arr = got[name]
        if r_arr.size == 0:
            continue
        if not np.all(np.isfinite(r_arr)) or not np.all(np.isfinite(g_arr)):
            return fail(f"{name} contains non-finite values")
        abs_diff = np.abs(r_arr - g_arr)
        idx_a = int(np.argmax(abs_diff))
        ae = float(abs_diff.flat[idx_a])
        if ae > max_abs:
            max_abs = ae
            worst_abs = f"{name}[{idx_a}] (ref={r_arr.flat[idx_a]:.15g}, got={g_arr.flat[idx_a]:.15g})"

        bounded = abs_diff / np.maximum(1.0, np.abs(r_arr))
        idx_b = int(np.argmax(bounded))
        be = float(bounded.flat[idx_b])
        if be > max_bounded:
            max_bounded = be
            worst_bounded = f"{name}[{idx_b}] (ref={r_arr.flat[idx_b]:.15g}, got={g_arr.flat[idx_b]:.15g})"

        nz = np.abs(r_arr) > 0.0
        if np.any(nz):
            true_rel = np.zeros_like(abs_diff)
            true_rel[nz] = abs_diff[nz] / np.abs(r_arr[nz])
            idx_r = int(np.argmax(true_rel))
            re_val = float(true_rel.flat[idx_r])
            if re_val > max_true_rel:
                max_true_rel = re_val
                worst_true_rel = f"{name}[{idx_r}] (ref={r_arr.flat[idx_r]:.15g}, got={g_arr.flat[idx_r]:.15g})"

    return {
        "pass": max_bounded <= tol,
        "max_bounded_err": max_bounded,
        "worst_bounded_field": worst_bounded,
        "max_true_rel_err": max_true_rel,
        "worst_true_rel_field": worst_true_rel,
        "max_abs_err": max_abs,
        "worst_abs_field": worst_abs,
    }


def compare_results(ref: dict, got: dict, tol: float = 1e-12) -> tuple[bool, float, str]:
    d = compare_results_detailed(ref, got, tol=tol)
    return d["pass"], d["max_bounded_err"], d["worst_bounded_field"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent NumPy LMP oracle and Class-A comparator.")
    parser.add_argument("input_bin", type=Path, help="Input LMP1 binary file.")
    parser.add_argument("--compare", type=Path, help="Compare an LMPO binary file against oracle.")
    parser.add_argument("--tol", type=float, default=1e-12, help="Max bounded error tolerance (default 1e-12).")
    parser.add_argument("--summary-json", type=Path, help="Optional path to dump oracle summary JSON.")
    args = parser.parse_args()

    inp = load_lmp1(args.input_bin)
    ref = compute_oracle(inp)

    if args.summary_json:
        out_obj = {
            "n_zones": ref["n_zones"], "n_hours": ref["n_hours"],
            "n_pairs": ref["n_pairs"], "n_boot": ref["n_boot"],
            "zones": ref["zones"], "pairs": ref["pairs"],
        }
        args.summary_json.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")

    if args.compare:
        got = load_lmpo(args.compare)
        d = compare_results_detailed(ref, got, tol=args.tol)
        status = "PASS" if d["pass"] else "FAIL"
        print(
            f"{status}: {args.compare.name} vs NumPy oracle | "
            f"bounded_err={d['max_bounded_err']:.3e} (tol={args.tol:.0e}) | "
            f"true_rel_err={d['max_true_rel_err']:.3e} | "
            f"abs_err={d['max_abs_err']:.3e} | worst={d['worst_bounded_field']}"
        )
        return 0 if d["pass"] else 1

    print(f"Oracle computed: Z={ref['n_zones']} T={ref['n_hours']} P={ref['n_pairs']} B={ref['n_boot']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
