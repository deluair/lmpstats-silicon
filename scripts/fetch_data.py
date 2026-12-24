#!/usr/bin/env python3
"""Fetch, parse, align, and verify NYISO 2025 primary-source electricity market data.

Default mode is read-only `--verify`, which fails closed on missing, empty, or
mismatched `data/manifest.json`. Pass `--download` to fetch all 12 monthly ZIP
archives for calendar year 2025 from https://mis.nyiso.com/public/csv/,
verify DST-aware hourly alignment across all 11 internal NYISO zones (A-K),
emit the canonical binary input `data/nyiso_2025_lmp.bin`, and write
`data/nyiso_2025_meta.json` and `data/manifest.json`.
"""

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import struct
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"
BIN_PATH = DATA_DIR / "nyiso_2025_lmp.bin"
META_PATH = DATA_DIR / "nyiso_2025_meta.json"

YEAR = 2025
MONTHS = [f"{YEAR}{m:02d}01" for m in range(1, 13)]

# Canonical NYISO 11 internal load zones ordered A..K (PTID 61752..61762)
NYISO_ZONES: List[Tuple[str, str, int]] = [
    ("A", "WEST", 61752),
    ("B", "GENESE", 61753),
    ("C", "CENTRL", 61754),
    ("D", "NORTH", 61755),
    ("E", "MHK VL", 61756),
    ("F", "CAPITL", 61757),
    ("G", "HUD VL", 61758),
    ("H", "MILLWD", 61759),
    ("I", "DUNWOD", 61760),
    ("J", "N.Y.C.", 61761),
    ("K", "LONGIL", 61762),
]
ZONE_INDEX: Dict[str, int] = {name: i for i, (_, name, _) in enumerate(NYISO_ZONES)}
N_ZONES = len(NYISO_ZONES)

# Binary header constants (LMP1)
MAGIC = b"LMP1"
VERSION = 1
DEFAULT_N_BOOT = 1000
DEFAULT_BLOCK_LEN = 24
DEFAULT_SEED = 0x20251150C0FFEE01
DEFAULT_SCARCITY_T1 = 100.0
DEFAULT_SCARCITY_T2 = 250.0
DEFAULT_CAP_EPS = 1.0

FEEDS = {
    "damlbmp": ("damlbmp", "damlbmp_zone_csv.zip"),
    "palIntegrated": ("palIntegrated", "palIntegrated_csv.zip"),
    "btmactualforecast": ("btmactualforecast", "BTMEstimatedActual_csv.zip"),
    "rtfuelmix": ("rtfuelmix", "rtfuelmix_csv.zip"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def tz_offset_hours(tz_str: str) -> int:
    tz = tz_str.strip().upper()
    if tz == "EST":
        return -5
    if tz == "EDT":
        return -4
    raise ValueError(f"Unsupported NYISO time zone label: {tz_str!r}")


def parse_utc_epoch_seconds(ts_str: str, tz_str: str) -> int:
    s = ts_str.strip()
    fmt = "%m/%d/%Y %H:%M:%S" if len(s) == 19 else "%m/%d/%Y %H:%M"
    naive = dt.datetime.strptime(s, fmt)
    offset = dt.timedelta(hours=tz_offset_hours(tz_str))
    aware = naive.replace(tzinfo=dt.timezone(offset))
    return int(aware.timestamp())


def build_expected_utc_hours_2025() -> List[int]:
    # 2025-01-01 00:00 EST (UTC-5) through 2025-12-31 23:00 EST (UTC-5)
    start_utc = int(dt.datetime(2025, 1, 1, 5, 0, tzinfo=dt.timezone.utc).timestamp()) // 3600
    end_utc = int(dt.datetime(2026, 1, 1, 4, 0, tzinfo=dt.timezone.utc).timestamp()) // 3600
    hours = list(range(start_utc, end_utc + 1))
    assert len(hours) == 8760, f"Expected 8760 hours for 2025, got {len(hours)}"
    return hours


def download_all_zips() -> List[Dict[str, object]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for feed_key, (folder, suffix) in FEEDS.items():
        feed_dir = RAW_DIR / feed_key
        feed_dir.mkdir(parents=True, exist_ok=True)
        for ym in MONTHS:
            fname = f"{ym}{suffix}"
            url = f"https://mis.nyiso.com/public/csv/{folder}/{fname}"
            dst = feed_dir / fname
            if not dst.exists() or dst.stat().st_size == 0:
                print(f"Downloading {url} ...", flush=True)
                subprocess.run(
                    ["curl", "-fsSL", "--retry", "3", "--retry-delay", "2", "-o", str(dst), url],
                    check=True,
                )
            records.append(
                {
                    "feed": feed_key,
                    "month": ym[:6],
                    "relpath": str(dst.relative_to(ROOT)),
                    "url": url,
                    "bytes": dst.stat().st_size,
                    "sha256": sha256_file(dst),
                }
            )
    return records


def parse_damlbmp(expected_hours: List[int]) -> Tuple[List[List[float]], List[List[float]], List[List[float]], Dict[str, int]]:
    """Parse NYISO DAM Zonal LBMP.

    NYISO accounting identity:
        LBMP = Reference_Energy + Marginal_Cost_Losses - Marginal_Cost_Congestion
    We store sign-normalized Congestion = -Marginal_Cost_Congestion so that:
        LBMP = Energy + Losses + Congestion
    """
    hour_to_idx = {h: i for i, h in enumerate(expected_hours)}
    T = len(expected_hours)
    lbmp = [[math.nan] * T for _ in range(N_ZONES)]
    mcl = [[math.nan] * T for _ in range(N_ZONES)]
    cong = [[math.nan] * T for _ in range(N_ZONES)]

    # 2025 US Eastern DST transitions:
    # Spring forward: 2025-03-09 02:00 EST -> 03:00 EDT (23-hour day)
    # Fall back:      2025-11-02 01:00 appears twice (first EDT, second EST) (25-hour day)
    dst_start_naive = dt.datetime(2025, 3, 9, 2, 0)
    dst_end_naive = dt.datetime(2025, 11, 2, 2, 0)
    dst_ambig_naive = dt.datetime(2025, 11, 2, 1, 0)

    seen_ambig: Dict[int, int] = defaultdict(int)
    day_hour_counts: Dict[str, int] = defaultdict(int)

    for ym in MONTHS:
        zpath = RAW_DIR / "damlbmp" / f"{ym}damlbmp_zone_csv.zip"
        with zipfile.ZipFile(zpath) as zf:
            for member in sorted(zf.namelist()):
                if not member.endswith(".csv"):
                    continue
                text = zf.read(member).decode("utf-8-sig")
                reader = csv.DictReader(io.StringIO(text))
                for row in reader:
                    zname = row["Name"].strip()
                    if zname not in ZONE_INDEX:
                        continue
                    zi = ZONE_INDEX[zname]
                    ts_s = row["Time Stamp"].strip()
                    naive = dt.datetime.strptime(ts_s, "%m/%d/%Y %H:%M")
                    if naive == dst_ambig_naive:
                        occ = seen_ambig[zi]
                        seen_ambig[zi] += 1
                        tz_str = "EDT" if occ == 0 else "EST"
                    elif dst_start_naive <= naive < dst_end_naive:
                        tz_str = "EDT"
                    else:
                        tz_str = "EST"
                    utc_h = parse_utc_epoch_seconds(ts_s, tz_str) // 3600
                    ti = hour_to_idx.get(utc_h)
                    if ti is None:
                        continue
                    p_val = float(row["LBMP ($/MWHr)"])
                    l_val = float(row["Marginal Cost Losses ($/MWHr)"])
                    mcc_nyiso = float(row["Marginal Cost Congestion ($/MWHr)"])
                    lbmp[zi][ti] = p_val
                    mcl[zi][ti] = l_val
                    cong[zi][ti] = -mcc_nyiso
                    if zi == 0:
                        day_hour_counts[naive.strftime("%Y-%m-%d")] += 1

    # Verify zero missing values
    for zi, (_, zname, _) in enumerate(NYISO_ZONES):
        missing = [t for t in range(T) if math.isnan(lbmp[zi][t])]
        if missing:
            raise RuntimeError(f"damlbmp missing {len(missing)} hours for zone {zname}, first={missing[:5]}")

    stats = {
        "spring_forward_2025_03_09_hours": day_hour_counts["2025-03-09"],
        "fall_back_2025_11_02_hours": day_hour_counts["2025-11-02"],
        "total_hours": T,
    }
    return lbmp, mcl, cong, stats


def parse_pal_integrated(expected_hours: List[int]) -> Tuple[List[List[float]], int]:
    """Parse NYISO hourly integrated actual zonal load (`palIntegrated`)."""
    hour_to_idx = {h: i for i, h in enumerate(expected_hours)}
    T = len(expected_hours)
    load = [[math.nan] * T for _ in range(N_ZONES)]

    for ym in MONTHS:
        zpath = RAW_DIR / "palIntegrated" / f"{ym}palIntegrated_csv.zip"
        with zipfile.ZipFile(zpath) as zf:
            for member in sorted(zf.namelist()):
                if not member.endswith(".csv"):
                    continue
                text = zf.read(member).decode("utf-8-sig")
                reader = csv.DictReader(io.StringIO(text))
                for row in reader:
                    zname = row["Name"].strip()
                    if zname not in ZONE_INDEX:
                        continue
                    raw_val = row["Integrated Load"].strip()
                    if not raw_val:
                        continue
                    zi = ZONE_INDEX[zname]
                    utc_h = parse_utc_epoch_seconds(row["Time Stamp"], row["Time Zone"]) // 3600
                    ti = hour_to_idx.get(utc_h)
                    if ti is None:
                        continue
                    load[zi][ti] = float(raw_val)

    # Check missing values and linearly interpolate ONLY if tiny isolated telemetry gaps exist
    imputed = 0
    for zi, (_, zname, _) in enumerate(NYISO_ZONES):
        for t in range(T):
            if math.isnan(load[zi][t]):
                # Find nearest valid neighbors
                lo = t - 1
                while lo >= 0 and math.isnan(load[zi][lo]):
                    lo -= 1
                hi = t + 1
                while hi < T and math.isnan(load[zi][hi]):
                    hi += 1
                if lo >= 0 and hi < T:
                    frac = (t - lo) / (hi - lo)
                    load[zi][t] = load[zi][lo] + frac * (load[zi][hi] - load[zi][lo])
                elif lo >= 0:
                    load[zi][t] = load[zi][lo]
                elif hi < T:
                    load[zi][t] = load[zi][hi]
                else:
                    raise RuntimeError(f"palIntegrated completely empty for zone {zname}")
                imputed += 1
            if load[zi][t] < 0.0:
                load[zi][t] = 0.0

    if imputed > 50:
        raise RuntimeError(f"Too many missing palIntegrated entries ({imputed}); aborting.")
    return load, imputed


def parse_btm_solar(expected_hours: List[int]) -> Tuple[List[List[float]], int]:
    """Parse NYISO BTM Solar Estimated Actuals (`btmactualforecast` / `BTMEstimatedActual`)."""
    hour_to_idx = {h: i for i, h in enumerate(expected_hours)}
    T = len(expected_hours)
    solar = [[math.nan] * T for _ in range(N_ZONES)]

    for ym in MONTHS:
        zpath = RAW_DIR / "btmactualforecast" / f"{ym}BTMEstimatedActual_csv.zip"
        with zipfile.ZipFile(zpath) as zf:
            for member in sorted(zf.namelist()):
                if not member.endswith(".csv"):
                    continue
                text = zf.read(member).decode("utf-8-sig")
                reader = csv.DictReader(io.StringIO(text))
                for row in reader:
                    zname = row["Zone Name"].strip()
                    if zname not in ZONE_INDEX:
                        continue
                    raw_val = row["MW Value"].strip()
                    if not raw_val:
                        continue
                    zi = ZONE_INDEX[zname]
                    utc_h = parse_utc_epoch_seconds(row["Time Stamp"], row["Time Zone"]) // 3600
                    ti = hour_to_idx.get(utc_h)
                    if ti is None:
                        continue
                    v = float(raw_val)
                    solar[zi][ti] = max(0.0, v)

    imputed = 0
    for zi, (_, zname, _) in enumerate(NYISO_ZONES):
        for t in range(T):
            if math.isnan(solar[zi][t]):
                lo = t - 1
                while lo >= 0 and math.isnan(solar[zi][lo]):
                    lo -= 1
                hi = t + 1
                while hi < T and math.isnan(solar[zi][hi]):
                    hi += 1
                if lo >= 0 and hi < T:
                    solar[zi][t] = 0.5 * (solar[zi][lo] + solar[zi][hi])
                elif lo >= 0:
                    solar[zi][t] = solar[zi][lo]
                elif hi < T:
                    solar[zi][t] = solar[zi][hi]
                else:
                    raise RuntimeError(f"btmdaforecast completely empty for zone {zname}")
                imputed += 1
    if imputed > 100:
        raise RuntimeError(f"Too many missing btmdaforecast entries ({imputed}); aborting.")
    return solar, imputed


def parse_rt_wind(expected_hours: List[int]) -> Tuple[List[float], int]:
    """Parse NYISO Real-Time Fuel Mix (`rtfuelmix`) Wind MW, averaged to exact hours.

    `rtfuelmix` uses 5-minute interval-ending timestamps (00:05..01:00 belongs to
    hour beginning 00:00), so `(utc_sec - 1) // 3600` aligns each 5-minute
    interval to its exact hour beginning.
    """
    hour_to_idx = {h: i for i, h in enumerate(expected_hours)}
    T = len(expected_hours)
    wind_sum = [0.0] * T
    wind_cnt = [0] * T

    for ym in MONTHS:
        zpath = RAW_DIR / "rtfuelmix" / f"{ym}rtfuelmix_csv.zip"
        with zipfile.ZipFile(zpath) as zf:
            for member in sorted(zf.namelist()):
                if not member.endswith(".csv"):
                    continue
                text = zf.read(member).decode("utf-8-sig")
                reader = csv.DictReader(io.StringIO(text))
                for row in reader:
                    if row["Fuel Category"].strip() != "Wind":
                        continue
                    raw_val = row["Gen MW"].strip()
                    if not raw_val:
                        continue
                    utc_sec = parse_utc_epoch_seconds(row["Time Stamp"], row["Time Zone"])
                    utc_h = (utc_sec - 1) // 3600
                    ti = hour_to_idx.get(utc_h)
                    if ti is None:
                        continue
                    wind_sum[ti] += max(0.0, float(raw_val))
                    wind_cnt[ti] += 1

    wind = [math.nan] * T
    imputed = 0
    for t in range(T):
        if wind_cnt[t] > 0:
            wind[t] = wind_sum[t] / wind_cnt[t]
    for t in range(T):
        if math.isnan(wind[t]):
            lo = t - 1
            while lo >= 0 and math.isnan(wind[lo]):
                lo -= 1
            hi = t + 1
            while hi < T and math.isnan(wind[hi]):
                hi += 1
            if lo >= 0 and hi < T:
                wind[t] = 0.5 * (wind[lo] + wind[hi])
            elif lo >= 0:
                wind[t] = wind[lo]
            elif hi < T:
                wind[t] = wind[hi]
            else:
                raise RuntimeError("rtfuelmix Wind completely empty")
            imputed += 1
    if imputed > 50:
        raise RuntimeError(f"Too many missing rtfuelmix Wind hours ({imputed}); aborting.")
    return wind, imputed


def write_binary_dataset(
    lbmp: List[List[float]],
    mcl: List[List[float]],
    cong: List[List[float]],
    load: List[List[float]],
    solar: List[List[float]],
    wind: List[float],
) -> None:
    T = len(wind)
    header = struct.pack(
        "<4sIIIIIQdddQ",
        MAGIC,
        VERSION,
        N_ZONES,
        T,
        DEFAULT_N_BOOT,
        DEFAULT_BLOCK_LEN,
        DEFAULT_SEED,
        DEFAULT_SCARCITY_T1,
        DEFAULT_SCARCITY_T2,
        DEFAULT_CAP_EPS,
        0,
    )
    assert len(header) == 64

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with BIN_PATH.open("wb") as f:
        f.write(header)
        for arr in (lbmp, mcl, cong, load, solar):
            for zi in range(N_ZONES):
                f.write(struct.pack(f"<{T}d", *arr[zi]))
        f.write(struct.pack(f"<{T}d", *wind))


def verify_manifest(verify_raw: bool = False) -> int:
    if not MANIFEST_PATH.exists():
        print(f"FAIL: manifest missing: {MANIFEST_PATH}", file=sys.stderr)
        return 1
    raw_text = MANIFEST_PATH.read_text(encoding="utf-8").strip()
    if not raw_text:
        print(f"FAIL: manifest is empty: {MANIFEST_PATH}", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        print(f"FAIL: invalid manifest JSON: {exc}", file=sys.stderr)
        return 1

    derived = manifest.get("derived_files")
    raw_sources = manifest.get("raw_sources")
    if not isinstance(derived, list) or len(derived) == 0:
        print("FAIL: manifest derived_files missing or empty", file=sys.stderr)
        return 1
    if not isinstance(raw_sources, list) or len(raw_sources) < 48:
        print("FAIL: manifest raw_sources missing or incomplete (expected 48 monthly NYISO ZIPs)", file=sys.stderr)
        return 1

    checked = 0
    for entry in derived:
        p = ROOT / entry["relpath"]
        if not p.exists():
            print(f"FAIL: missing derived file: {entry['relpath']}", file=sys.stderr)
            return 1
        actual_bytes = p.stat().st_size
        actual_sha = sha256_file(p)
        if actual_bytes != entry["bytes"] or actual_sha != entry["sha256"]:
            print(
                f"FAIL: hash/size mismatch for {entry['relpath']}: "
                f"got ({actual_bytes}, {actual_sha}), expected ({entry['bytes']}, {entry['sha256']})",
                file=sys.stderr,
            )
            return 1
        checked += 1

    raw_checked = 0
    for entry in raw_sources:
        p = ROOT / entry["relpath"]
        if verify_raw or p.exists():
            if not p.exists():
                print(f"FAIL: missing raw archive (requested --verify-raw): {entry['relpath']}", file=sys.stderr)
                return 1
            actual_bytes = p.stat().st_size
            actual_sha = sha256_file(p)
            if actual_bytes != entry["bytes"] or actual_sha != entry["sha256"]:
                print(
                    f"FAIL: hash/size mismatch for raw {entry['relpath']}: "
                    f"got ({actual_bytes}, {actual_sha}), expected ({entry['bytes']}, {entry['sha256']})",
                    file=sys.stderr,
                )
                return 1
            raw_checked += 1

    print(
        f"PASS: manifest verified ({checked} derived files, {raw_checked}/{len(raw_sources)} raw archives present & verified)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="NYISO 2025 LMP dataset fetcher and SHA-256 verifier.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true", help="Read-only SHA-256 verification against data/manifest.json (default).")
    group.add_argument("--download", action="store_true", help="Download all 48 monthly NYISO 2025 ZIP archives and build binary dataset + manifest.")
    parser.add_argument("--verify-raw", action="store_true", help="In --verify mode, also require all 48 raw ZIP archives to exist locally.")
    args = parser.parse_args()

    if not args.download:
        return verify_manifest(verify_raw=args.verify_raw)

    raw_records = download_all_zips()
    expected_hours = build_expected_utc_hours_2025()

    print("Parsing NYISO 2025 DAM Zonal LBMP ...", flush=True)
    lbmp, mcl, cong, dst_stats = parse_damlbmp(expected_hours)
    print("Parsing NYISO 2025 Integrated Actual Zonal Load ...", flush=True)
    load, load_imputed = parse_pal_integrated(expected_hours)
    print("Parsing NYISO 2025 BTM Solar Zonal Estimated Actuals ...", flush=True)
    solar, solar_imputed = parse_btm_solar(expected_hours)
    print("Parsing NYISO 2025 RT Fuel Mix Wind ...", flush=True)
    wind, wind_imputed = parse_rt_wind(expected_hours)

    write_binary_dataset(lbmp, mcl, cong, load, solar, wind)

    meta = {
        "dataset": "NYISO 2025 Day-Ahead Zonal LBMP + Integrated Load + BTM Solar Estimated Actuals + RT Wind",
        "year": YEAR,
        "n_zones": N_ZONES,
        "n_hours": len(expected_hours),
        "utc_start": dt.datetime.fromtimestamp(expected_hours[0] * 3600, tz=dt.timezone.utc).isoformat(),
        "utc_end": dt.datetime.fromtimestamp(expected_hours[-1] * 3600, tz=dt.timezone.utc).isoformat(),
        "dst": dst_stats,
        "zones": [{"letter": l, "name": n, "ptid": p, "index": i} for i, (l, n, p) in enumerate(NYISO_ZONES)],
        "sign_convention": "NYISO LBMP = Energy + Marginal_Cost_Losses - Marginal_Cost_Congestion; binary stores Congestion = -MCC_nyiso so LBMP = Energy + Losses + Congestion",
        "imputation_counts": {
            "damlbmp": 0,
            "palIntegrated_zone_hours": load_imputed,
            "btmactualforecast_zone_hours": solar_imputed,
            "rtfuelmix_wind_hours": wind_imputed,
        },
        "defaults": {
            "n_boot": DEFAULT_N_BOOT,
            "block_len": DEFAULT_BLOCK_LEN,
            "seed": f"0x{DEFAULT_SEED:016x}",
            "scarcity_t1": DEFAULT_SCARCITY_T1,
            "scarcity_t2": DEFAULT_SCARCITY_T2,
            "cap_eps": DEFAULT_CAP_EPS,
        },
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "year": YEAR,
        "source_authority": "New York Independent System Operator (NYISO) MIS Public CSV Archives",
        "source_base_url": "https://mis.nyiso.com/public/csv/",
        "derived_files": [
            {
                "relpath": str(BIN_PATH.relative_to(ROOT)),
                "bytes": BIN_PATH.stat().st_size,
                "sha256": sha256_file(BIN_PATH),
            },
            {
                "relpath": str(META_PATH.relative_to(ROOT)),
                "bytes": META_PATH.stat().st_size,
                "sha256": sha256_file(META_PATH),
            },
        ],
        "raw_sources": raw_records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Built {BIN_PATH} ({BIN_PATH.stat().st_size:,} bytes)")
    print(f"DST check: {dst_stats}")
    print(f"Imputations: load={load_imputed}, solar={solar_imputed}, wind={wind_imputed}")
    return verify_manifest(verify_raw=True)


if __name__ == "__main__":
    raise SystemExit(main())
