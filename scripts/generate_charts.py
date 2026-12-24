#!/usr/bin/env python3
"""Generate dark-mode benchmark & NYISO 2025 LMP visual assets directly from data/benchmark_results.json."""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_lmpstats_cache")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
BENCH_JSON = ROOT / "data" / "benchmark_results.json"
ASSETS_DIR = ROOT / "assets"

BG = "#0D1117"
PANEL = "#161B22"
GRID = "#30363D"
TEXT = "#E6EDF3"
MUTED = "#8B949E"
CYAN = "#58A6FF"
EMERALD = "#3FB950"
AMBER = "#D29922"
CORAL = "#F78166"
PURPLE = "#BC8CFF"


def make_benchmark_chart(data: dict) -> Path:
    b = data["binaries"]
    sp = data["speedups"]
    fnd = data["nyiso_2025_findings"]
    zones = fnd["zones"]
    roll = fnd["rolling_168h_daily_std"]

    fig = plt.figure(figsize=(16.2, 10.4), dpi=180, facecolor=BG)
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.26, left=0.135, right=0.975, top=0.88, bottom=0.09)

    cpu = data["environment"]["cpu_brand"]
    arm_sz = b["arm64_neon"]["bytes"]
    neon_cnt = b["arm64_neon"]["otool"]["neon_vec_instructions"]
    fig.suptitle(
        "lmpstats-silicon — Raw Apple Silicon ARM64+NEON Wholesale LMP Analytics (NYISO 2025)",
        color=TEXT, fontsize=15, fontweight="bold", y=0.955,
    )
    fig.text(
        0.5, 0.918,
        f"{cpu}  |  11 NYISO Zones × 8,760 h (55 Pairs, 168h/720h Rolling Vol, B=1,000 Bootstrap)  |  "
        f"{arm_sz:,} B Zero-libc Mach-O ({neon_cnt} NEON ops)  |  Class-A < 1e-12 vs NumPy",
        color=MUTED, fontsize=10, ha="center",
    )

    # Panel 1: Compute Latency Comparison
    ax1 = fig.add_subplot(gs[0, 0], facecolor=PANEL)
    labels = [
        "Raw ARM64+NEON\n(Zero-libc Mach-O)",
        "Matched NEON-C\n(clang -O3)",
        "Matched Scalar-C\n(no-vectorize)",
        "Python / NumPy\nOracle",
    ]
    vals = [
        b["arm64_neon"]["compute"]["median_ms"],
        b["c_neon"]["compute"]["median_ms"],
        b["c_scalar"]["compute"]["median_ms"],
        b["python_numpy_oracle"]["compute"]["median_ms"],
    ]
    colors = [EMERALD, CYAN, AMBER, CORAL]
    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, vals, color=colors, height=0.58, edgecolor="#0D1117", linewidth=1.2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, color=TEXT, fontsize=9.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Median Compute Latency (ms, lower is better)", color=MUTED, fontsize=9.5)
    ax1.set_title("A. Compute Latency (Interleaved Multi-Rep, Live CNTFRQ_EL0)", color=TEXT, fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlim(0, max(vals) * 1.28)
    ax1.grid(axis="x", color=GRID, linestyle="--", alpha=0.6)
    ax1.tick_params(colors=MUTED)
    for spine in ax1.spines.values():
        spine.set_color(GRID)
    speed_tags = [
        f"{vals[0]:.2f} ms (1.00×)",
        f"{vals[1]:.2f} ms ({sp['arm64_vs_c_neon_compute']:.2f}× slower)",
        f"{vals[2]:.2f} ms ({sp['arm64_vs_c_scalar_compute']:.2f}× slower)",
        f"{vals[3]:.1f} ms ({sp['arm64_vs_python_oracle_compute']:.1f}× slower)",
    ]
    for bar, tag in zip(bars, speed_tags):
        ax1.text(bar.get_width() + max(vals) * 0.015, bar.get_y() + bar.get_height() / 2,
                 tag, va="center", ha="left", color=TEXT, fontsize=8.8, fontweight="bold")

    # Panel 2: NYISO 2025 Zonal TW vs LW LBMP & Congestion Premium
    ax2 = fig.add_subplot(gs[0, 1], facecolor=PANEL)
    zn = [z["name"] for z in zones]
    x = np.arange(len(zn))
    tw_vals = np.array([z["tw_mean"] for z in zones])
    lw_vals = np.array([z["lw_mean"] for z in zones])
    e_ref = float(zones[0]["energy_mean"])
    c_vals = np.array([z["cong_mean"] for z in zones])

    bw = 0.36
    ax2.bar(x - bw / 2, tw_vals, width=bw, label="Time-Weighted Mean LBMP", color=CYAN, alpha=0.92)
    ax2.bar(x + bw / 2, lw_vals, width=bw, label="Load-Weighted Mean LBMP", color=EMERALD, alpha=0.92)
    ax2.axhline(e_ref, color=AMBER, linestyle="--", linewidth=1.4, label=f"Reference Energy (\\${e_ref:.2f}/MWh)")
    ax2.plot(x, c_vals, color=CORAL, marker="D", linewidth=1.8, markersize=5.0, label="Congestion Component (-MCC)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(zn, rotation=32, ha="right", color=TEXT, fontsize=8.5)
    ax2.set_ylabel("$/MWh (2025 Annual Mean)", color=MUTED, fontsize=9.5)
    ax2.set_ylim(-5, max(lw_vals) * 1.18)
    ax2.set_title("B. NYISO 2025 Zonal LBMP, Load-Weighting & Congestion (West → Long Island)", color=TEXT, fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(axis="y", color=GRID, linestyle="--", alpha=0.6)
    ax2.tick_params(colors=MUTED)
    for spine in ax2.spines.values():
        spine.set_color(GRID)
    ax2.legend(loc="upper left", fontsize=7.8, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, framealpha=0.92, ncol=2)

    # Panel 3: Solar vs Wind Capture Rates with 95% Day-Block Bootstrap CIs
    ax3 = fig.add_subplot(gs[1, 0], facecolor=PANEL)
    sol_cr = np.array([z["solar_cap_rate"] for z in zones])
    sol_lo = sol_cr - np.array([z["solar_cr_ci_lo"] for z in zones])
    sol_hi = np.array([z["solar_cr_ci_hi"] for z in zones]) - sol_cr
    wnd_cr = np.array([z["wind_cap_rate"] for z in zones])
    wnd_lo = wnd_cr - np.array([z["wind_cr_ci_lo"] for z in zones])
    wnd_hi = np.array([z["wind_cr_ci_hi"] for z in zones]) - wnd_cr

    w = 0.36
    ax3.axhline(1.0, color=MUTED, linestyle="--", linewidth=1.1, label="Baseload Parity (CR = 1.00)")
    ax3.errorbar(x - w / 2, sol_cr, yerr=[sol_lo, sol_hi], fmt="s", color=AMBER, ecolor=AMBER,
                 capsize=3.5, markersize=5.5, linewidth=1.4, label="Zonal BTM Solar CR (95% CI)")
    ax3.errorbar(x + w / 2, wnd_cr, yerr=[wnd_lo, wnd_hi], fmt="o", color=CYAN, ecolor=CYAN,
                 capsize=3.5, markersize=5.5, linewidth=1.4, label="NYCA Wind CR (95% CI)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(zn, rotation=32, ha="right", color=TEXT, fontsize=8.5)
    ax3.set_ylabel("Capture Rate (P_cap / P_bar)", color=MUTED, fontsize=9.5)
    ax3.set_ylim(0.72, 1.12)
    ax3.set_title("C. Renewable Capture Rates & B=1,000 Day-Block Bootstrap 95% CIs", color=TEXT, fontsize=11, fontweight="bold", pad=10)
    ax3.grid(axis="y", color=GRID, linestyle="--", alpha=0.6)
    ax3.tick_params(colors=MUTED)
    for spine in ax3.spines.values():
        spine.set_color(GRID)
    ax3.legend(loc="lower right", fontsize=8.0, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, framealpha=0.9)

    # Panel 4: Rolling 168-Hour (7-Day) Congestion Spread Volatility Trajectories
    ax4 = fig.add_subplot(gs[1, 1], facecolor=PANEL)
    days = np.arange(len(roll["nyc_west"]))
    hc = fnd["highlighted_corridors"]
    ax4.plot(days, roll["longil_west"], color=CORAL, linewidth=1.5, alpha=0.95,
             label=f"LONGIL - WEST (mean \\${hc['longil_west']['mean_spread']:.2f}, P99 \\${hc['longil_west']['p99_spread']:.2f})")
    ax4.plot(days, roll["longil_north"], color=PURPLE, linewidth=1.3, alpha=0.88,
             label=f"LONGIL - NORTH (mean \\${hc['longil_north']['mean_spread']:.2f}, P99 \\${hc['longil_north']['p99_spread']:.2f})")
    ax4.plot(days, roll["nyc_west"], color=EMERALD, linewidth=1.5, alpha=0.95,
             label=f"N.Y.C. - WEST (mean \\${hc['nyc_west']['mean_spread']:.2f}, P99 \\${hc['nyc_west']['p99_spread']:.2f})")
    ax4.set_xlabel("2025 Calendar Day (168h / 7-Day Rolling Window)", color=MUTED, fontsize=9.5)
    ax4.set_ylabel("Rolling Spread Std Dev ($/MWh)", color=MUTED, fontsize=9.5)
    ax4.set_title("D. 168-Hour Rolling Spatial Congestion Volatility Across NYISO 2025", color=TEXT, fontsize=11, fontweight="bold", pad=10)
    ax4.grid(True, color=GRID, linestyle="--", alpha=0.6)
    ax4.tick_params(colors=MUTED)
    for spine in ax4.spines.values():
        spine.set_color(GRID)
    ax4.legend(loc="upper right", fontsize=8.0, facecolor=BG, edgecolor=GRID, labelcolor=TEXT, framealpha=0.9)

    out_path = ASSETS_DIR / "lmpstats_benchmark.png"
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return out_path


def make_header_banner(data: dict) -> Path:
    b = data["binaries"]
    sp = data["speedups"]
    cor = data["nyiso_2025_findings"]["highlighted_corridors"]
    roll = data["nyiso_2025_findings"]["rolling_168h_daily_std"]

    fig = plt.figure(figsize=(14.0, 4.2), dpi=160, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    # Subtle background waveform of real NYC-WEST 168h rolling volatility
    y_raw = np.array(roll["nyc_west"], dtype=float)
    x_wave = np.linspace(0.4, 13.6, len(y_raw))
    y_wave = 0.25 + (y_raw / max(y_raw.max(), 1.0)) * 1.15
    ax.fill_between(x_wave, 0.15, y_wave, color=CYAN, alpha=0.07)
    ax.plot(x_wave, y_wave, color=CYAN, alpha=0.28, linewidth=1.3)

    # Top accent line
    ax.plot([0.5, 13.5], [3.95, 3.95], color=EMERALD, linewidth=2.4)

    ax.text(0.55, 3.30, "lmpstats-silicon", color=TEXT, fontsize=30, fontweight="bold", family="monospace")
    ax.text(0.55, 2.72,
            "Raw Apple Silicon ARM64 + NEON Mach-O Kernel for Wholesale Electricity LMP Analytics",
            color=CYAN, fontsize=13.5, fontweight="bold")
    ax.text(0.55, 2.25,
            "NYISO 2025 Primary-Source DAM Zonal LBMP × Integrated Load × BTM Solar × RT Wind  (11 Zones, 8,760 h, 55 Pairs, B=1,000 Bootstrap)",
            color=MUTED, fontsize=10.2)

    # Four factual metric pills directly from benchmark_results.json (NO "AUDITED" badge!)
    pills = [
        ("BINARY SIZE", f"{b['arm64_neon']['bytes']:,} B", "Zero libc / libm", EMERALD),
        ("COMPUTE SPEED", f"{b['arm64_neon']['compute']['median_ms']:.2f} ms", f"{sp['arm64_vs_c_scalar_compute']:.2f}× vs Scalar-C", CYAN),
        ("NYC − WEST SPREAD", f"+${cor['nyc_west']['mean_spread']:.2f}/MWh", f"P99 ${cor['nyc_west']['p99_spread']:.2f}", CORAL),
        ("ORACLE MATCH", f"{b['arm64_neon']['oracle_check']['max_rel_err']:.1e}", "Class-A < 1e-12", PURPLE),
    ]
    for idx, (k, big, sub, col) in enumerate(pills):
        px = 0.55 + idx * 3.30
        rect = plt.Rectangle((px, 0.55), 3.05, 1.32, facecolor=PANEL, edgecolor=col, linewidth=1.5, alpha=0.94)
        ax.add_patch(rect)
        ax.text(px + 0.16, 1.58, k, color=MUTED, fontsize=8.3, fontweight="bold", family="monospace")
        ax.text(px + 0.16, 1.07, big, color=TEXT, fontsize=16.5, fontweight="bold", family="monospace")
        ax.text(px + 0.16, 0.72, sub, color=col, fontsize=8.8, fontweight="bold")

    out_path = ASSETS_DIR / "header.jpg"
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=BG, format="jpg", pil_kwargs={"quality": 93})
    plt.close(fig)
    return out_path


def main() -> int:
    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    p1 = make_benchmark_chart(data)
    p2 = make_header_banner(data)
    print(f"Generated {p1} ({p1.stat().st_size:,} B)")
    print(f"Generated {p2} ({p2.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
