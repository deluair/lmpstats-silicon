#!/usr/bin/env python3
"""Fetch, parse, align, and verify NYISO 2025 primary-source electricity market data.

Default mode is read-only `--verify`, which fails closed on missing, empty,
duplicate, extra, or mismatched entries in `data/manifest.json` (requiring the
exact 2 derived files + 48 monthly raw NYISO ZIP archives). Pass `--download`
to fetch missing ZIP archives from https://mis.nyiso.com/public/csv/,
`--rebuild` to rebuild from local raw ZIPs while verifying existing raw pins,
or `--refresh` to compare existing SHA-256 pins against newly built/downloaded
artifacts and explicitly report any pin changes.
"""

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import re
import struct
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"
BIN_PATH = DATA_DIR / "nyiso_2025_lmp.bin"
META_PATH = DATA_DIR / "nyiso_2025_meta.json"

YEAR = 2025
MONTHS = [f"{YEAR}{m:02d}01" for m in range(1, 13)]

# Canonical NYISO 11 internal load zones ordered A..K (PTID 61752..61762)
NYISO_ZONES: list[tuple[str, str, int]] = [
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
ZONE_INDEX: dict[str, int] = {name: i for i, (_, name, _) in enumerate(NYISO_ZONES)}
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

FEEDS: dict[str, tuple[str, str]] = {
    "damlbmp": ("damlbmp", "damlbmp_zone_csv.zip"),
    "palIntegrated": ("palIntegrated", "palIntegrated_csv.zip"),
    "btmactualforecast": ("btmactualforecast", "BTMEstimatedActual_csv.zip"),
    "rtfuelmix": ("rtfuelmix", "rtfuelmix_csv.zip"),
}

EXPECTED_DERIVED_RELPATHS: frozenset[str] = frozenset(
    {
        "data/nyiso_2025_lmp.bin",
        "data/nyiso_2025_meta.json",
    }
)

EXPECTED_RAW_RELPATHS: frozenset[str] = frozenset(
    {
        f"data/raw/{feed_key}/{ym}{suffix}"
        for feed_key, (_, suffix) in FEEDS.items()
        for ym in MONTHS
    }
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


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


def build_expected_utc_hours_2025() -> list[int]:
    # 2025-01-01 00:00 EST (UTC-5) through 2025-12-31 23:00 EST (UTC-5)
    start_utc = int(dt.datetime(2025, 1, 1, 5, 0, tzinfo=dt.timezone.utc).timestamp()) // 3600
    end_utc = int(dt.datetime(2026, 1, 1, 4, 0, tzinfo=dt.timezone.utc).timestamp()) // 3600
    hours = list(range(start_utc, end_utc + 1))
    assert len(hours) == 8760, f"Expected 8760 hours for 2025, got {len(hours)}"
    return hours


def linear_interpolate_series(vals: list[float], label: str) -> int:
    """Fill NaN gaps in-place using exact linear interpolation from original endpoints.

    For a contiguous gap at indices `lo+1 .. hi-1` bounded by valid endpoints
    `(lo, vals[lo])` and `(hi, vals[hi])`, each gap element `k` is set to:
        vals[lo] + ((k - lo) / (hi - lo)) * (vals[hi] - vals[lo])
    """
    n = len(vals)
    imputed = 0
    t = 0
    while t < n:
        if not math.isnan(vals[t]):
            t += 1
            continue
        lo = t - 1
        hi = t + 1
        while hi < n and math.isnan(vals[hi]):
            hi += 1
        if lo >= 0 and hi < n:
            v0 = vals[lo]
            v1 = vals[hi]
            span = float(hi - lo)
            for k in range(lo + 1, hi):
                vals[k] = v0 + ((k - lo) / span) * (v1 - v0)
                imputed += 1
        elif lo >= 0:
            v0 = vals[lo]
            for k in range(lo + 1, hi):
                vals[k] = v0
                imputed += 1
        elif hi < n:
            v1 = vals[hi]
            for k in range(0, hi):
                vals[k] = v1
                imputed += 1
        else:
            raise RuntimeError(f"{label} completely empty")
        t = hi
    return imputed


def collect_raw_zips(download: bool) -> list[dict[str, object]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for feed_key, (folder, suffix) in FEEDS.items():
        feed_dir = RAW_DIR / feed_key
        feed_dir.mkdir(parents=True, exist_ok=True)
        for ym in MONTHS:
            fname = f"{ym}{suffix}"
            url = f"https://mis.nyiso.com/public/csv/{folder}/{fname}"
            dst = feed_dir / fname
            if not dst.exists() or dst.stat().st_size == 0:
                if not download:
                    raise FileNotFoundError(f"Missing local raw archive (pass --download): {dst}")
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


def parse_damlbmp(
    expected_hours: list[int],
) -> tuple[list[list[float]], list[list[float]], list[list[float]], dict[str, int]]:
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

    seen_ambig: dict[int, int] = defaultdict(int)
    day_hour_counts: dict[str, int] = defaultdict(int)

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


def parse_pal_integrated(expected_hours: list[int]) -> tuple[list[list[float]], int]:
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
                    load[zi][ti] = max(0.0, float(raw_val))

    imputed = 0
    for zi, (_, zname, _) in enumerate(NYISO_ZONES):
        imputed += linear_interpolate_series(load[zi], f"palIntegrated zone {zname}")
        for t in range(T):
            if load[zi][t] < 0.0:
                load[zi][t] = 0.0

    if imputed > 50:
        raise RuntimeError(f"Too many missing palIntegrated entries ({imputed}); aborting.")
    return load, imputed


def parse_btm_solar(expected_hours: list[int]) -> tuple[list[list[float]], int]:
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
                    solar[zi][ti] = max(0.0, float(raw_val))

    imputed = 0
    for zi, (_, zname, _) in enumerate(NYISO_ZONES):
        imputed += linear_interpolate_series(solar[zi], f"btmactualforecast zone {zname}")
    if imputed > 100:
        raise RuntimeError(f"Too many missing btmactualforecast entries ({imputed}); aborting.")
    return solar, imputed


def parse_rt_wind(expected_hours: list[int]) -> tuple[list[float], int, dict[str, int]]:
    """Parse NYISO Real-Time Fuel Mix (`rtfuelmix`) Wind MW with exact duration-weighted integration.

    `rtfuelmix` uses interval-ending timestamps (normally 5-minute intervals, with
    sub-5-minute irregular RTD corrective intervals in ~961 hours). Each sorted
    observation `(ts_end, mw)` covers `(prev_ts_end, ts_end]` (with the initial
    interval anchored to `year_start_sec = expected_hours[0] * 3600`). Intervals
    crossing an hour boundary are split at exact `3600`-second boundaries so every
    hour receives the exact duration-weighted average:
        wind_mw[h] = sum(mw * dt_sec) / sum(dt_sec)
    """
    hour_to_idx = {h: i for i, h in enumerate(expected_hours)}
    T = len(expected_hours)
    year_start_sec = expected_hours[0] * 3600
    year_end_sec = (expected_hours[-1] + 1) * 3600

    obs: list[tuple[int, float]] = []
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
                    obs.append((utc_sec, max(0.0, float(raw_val))))

    obs.sort(key=lambda x: x[0])

    wind_num = [0.0] * T
    wind_dur = [0] * T
    obs_per_hour = [0] * T

    prev_sec = year_start_sec
    for ts_sec, mw in obs:
        if ts_sec <= prev_sec:
            continue
        seg_start = max(prev_sec, year_start_sec)
        seg_end = min(ts_sec, year_end_sec)
        if seg_end > seg_start:
            # Record observation count for its interval-ending hour
            end_h = (ts_sec - 1) // 3600
            end_ti = hour_to_idx.get(end_h)
            if end_ti is not None:
                obs_per_hour[end_ti] += 1
            cur = seg_start
            while cur < seg_end:
                cur_h = cur // 3600
                next_boundary = (cur_h + 1) * 3600
                step_end = min(seg_end, next_boundary)
                dt_sec = step_end - cur
                ti = hour_to_idx.get(cur_h)
                if ti is not None:
                    wind_num[ti] += mw * dt_sec
                    wind_dur[ti] += dt_sec
                cur = step_end
        prev_sec = ts_sec

    wind = [math.nan] * T
    for t in range(T):
        if wind_dur[t] > 0:
            wind[t] = wind_num[t] / float(wind_dur[t])

    imputed = linear_interpolate_series(wind, "rtfuelmix Wind")
    if imputed > 50:
        raise RuntimeError(f"Too many missing rtfuelmix Wind hours ({imputed}); aborting.")

    wind_stats = {
        "total_observations": len(obs),
        "irregular_hours_ne_12_obs": sum(1 for c in obs_per_hour if c != 12),
        "full_3600s_covered_hours": sum(1 for d in wind_dur if d == 3600),
    }
    return wind, imputed, wind_stats


def write_binary_dataset(
    lbmp: list[list[float]],
    mcl: list[list[float]],
    cong: list[list[float]],
    load: list[list[float]],
    solar: list[list[float]],
    wind: list[float],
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


def _validate_manifest_entries(
    entries: object,
    expected_relpaths: frozenset[str],
    section_name: str,
) -> tuple[bool, list[dict[str, object]], str]:
    if not isinstance(entries, list):
        return False, [], f"manifest {section_name} is not a list"

    seen: set[str] = set()
    validated: list[dict[str, object]] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            return False, [], f"manifest {section_name}[{idx}] is not an object"
        rel = entry.get("relpath")
        sz = entry.get("bytes")
        sha = entry.get("sha256")
        if not isinstance(rel, str) or not rel:
            return False, [], f"manifest {section_name}[{idx}] missing string relpath"
        if rel in seen:
            return False, [], f"manifest {section_name} contains duplicate relpath: {rel}"
        if not isinstance(sz, int) or isinstance(sz, bool) or sz < 0:
            return False, [], f"manifest {section_name}[{idx}] invalid bytes for {rel}"
        if not isinstance(sha, str) or not SHA256_RE.match(sha):
            return False, [], f"manifest {section_name}[{idx}] invalid sha256 for {rel}"
        seen.add(rel)
        validated.append(entry)

    missing = sorted(expected_relpaths - seen)
    extra = sorted(seen - expected_relpaths)
    if missing:
        return False, [], f"manifest {section_name} missing {len(missing)} required entries (first: {missing[0]})"
    if extra:
        return False, [], f"manifest {section_name} contains {len(extra)} unexpected extra entries (first: {extra[0]})"
    return True, validated, ""


def verify_manifest(verify_raw: bool = True) -> int:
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
    if not isinstance(manifest, dict):
        print("FAIL: manifest root must be a JSON object", file=sys.stderr)
        return 1

    ok_d, derived, err_d = _validate_manifest_entries(
        manifest.get("derived_files"), EXPECTED_DERIVED_RELPATHS, "derived_files"
    )
    if not ok_d:
        print(f"FAIL: {err_d}", file=sys.stderr)
        return 1

    ok_r, raw_sources, err_r = _validate_manifest_entries(
        manifest.get("raw_sources"), EXPECTED_RAW_RELPATHS, "raw_sources"
    )
    if not ok_r:
        print(f"FAIL: {err_r}", file=sys.stderr)
        return 1

    checked = 0
    for entry in derived:
        rel = str(entry["relpath"])
        p = ROOT / rel
        if not p.exists():
            print(f"FAIL: missing derived file: {rel}", file=sys.stderr)
            return 1
        actual_bytes = p.stat().st_size
        actual_sha = sha256_file(p)
        if actual_bytes != entry["bytes"] or actual_sha != entry["sha256"]:
            print(
                f"FAIL: hash/size mismatch for {rel}: "
                f"got ({actual_bytes}, {actual_sha}), expected ({entry['bytes']}, {entry['sha256']})",
                file=sys.stderr,
            )
            return 1
        checked += 1

    raw_checked = 0
    for entry in raw_sources:
        rel = str(entry["relpath"])
        p = ROOT / rel
        if verify_raw or p.exists():
            if not p.exists():
                print(f"FAIL: missing raw archive: {rel}", file=sys.stderr)
                return 1
            actual_bytes = p.stat().st_size
            actual_sha = sha256_file(p)
            if actual_bytes != entry["bytes"] or actual_sha != entry["sha256"]:
                print(
                    f"FAIL: hash/size mismatch for raw {rel}: "
                    f"got ({actual_bytes}, {actual_sha}), expected ({entry['bytes']}, {entry['sha256']})",
                    file=sys.stderr,
                )
                return 1
            raw_checked += 1

    print(
        f"PASS: exact-set manifest verified ({checked}/2 derived files, "
        f"{raw_checked}/48 raw archives verified on disk)"
    )
    return 0


def load_existing_pins() -> dict[str, tuple[int, str]]:
    if not MANIFEST_PATH.exists():
        return {}
    try:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}
    pins: dict[str, tuple[int, str]] = {}
    for section in ("derived_files", "raw_sources"):
        for entry in data.get(section, []) or []:
            if isinstance(entry, dict) and "relpath" in entry and "bytes" in entry and "sha256" in entry:
                pins[str(entry["relpath"])] = (int(entry["bytes"]), str(entry["sha256"]))
    return pins


def main() -> int:
    parser = argparse.ArgumentParser(description="NYISO 2025 LMP dataset fetcher and fail-closed SHA-256 verifier.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Read-only exact-set SHA-256 verification against data/manifest.json (default).",
    )
    mode.add_argument(
        "--download",
        action="store_true",
        help="Download missing NYISO 2025 ZIP archives, verify against existing pins, and build dataset.",
    )
    mode.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild binary dataset + metadata from local raw ZIPs (verifying raw pins first).",
    )
    mode.add_argument(
        "--refresh",
        action="store_true",
        help="Rebuild/download and explicitly compare old SHA-256 pins against new pins before updating manifest.",
    )
    parser.add_argument(
        "--derived-only",
        action="store_true",
        help="In --verify mode only, allow missing gitignored raw ZIPs on disk while still requiring exact 48+2 manifest entries and verifying derived files.",
    )
    args = parser.parse_args()

    is_mutating = args.download or args.rebuild or args.refresh
    if is_mutating and args.derived_only:
        parser.error("--derived-only is only valid in --verify mode")

    if not is_mutating:
        return verify_manifest(verify_raw=not args.derived_only)

    old_pins = load_existing_pins()
    raw_records = collect_raw_zips(download=(args.download or args.refresh))

    # Compare raw archive pins BEFORE overwriting manifest
    raw_drifts: list[str] = []
    for rec in raw_records:
        rel = str(rec["relpath"])
        if rel in old_pins:
            old_b, old_sha = old_pins[rel]
            if (int(rec["bytes"]), str(rec["sha256"])) != (old_b, old_sha):
                raw_drifts.append(f"{rel}: old={old_sha[:12]}({old_b}B) -> new={str(rec['sha256'])[:12]}({rec['bytes']}B)")
    if raw_drifts:
        print(f"Detected {len(raw_drifts)} raw archive pin changes:", file=sys.stderr)
        for line in raw_drifts:
            print(f"  {line}", file=sys.stderr)
        if not args.refresh:
            print("FAIL: raw archive SHA-256 changed relative to existing manifest; re-run with --refresh to accept.", file=sys.stderr)
            return 1

    expected_hours = build_expected_utc_hours_2025()

    print("Parsing NYISO 2025 DAM Zonal LBMP ...", flush=True)
    lbmp, mcl, cong, dst_stats = parse_damlbmp(expected_hours)
    print("Parsing NYISO 2025 Integrated Actual Zonal Load ...", flush=True)
    load, load_imputed = parse_pal_integrated(expected_hours)
    print("Parsing NYISO 2025 BTM Solar Zonal Estimated Actuals (exact linear gap fill) ...", flush=True)
    solar, solar_imputed = parse_btm_solar(expected_hours)
    print("Parsing NYISO 2025 RT Fuel Mix Wind (exact duration-weighted integration) ...", flush=True)
    wind, wind_imputed, wind_stats = parse_rt_wind(expected_hours)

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
        "preprocessing": {
            "btm_solar_gap_fill": "exact linear interpolation v0 + ((k - lo) / (hi - lo)) * (v1 - v0) across original gap endpoints",
            "rt_wind_hourly_aggregation": "exact duration-weighted integration across interval-ending RTD timestamps split at 3600s hour boundaries",
            "rt_wind_stats": wind_stats,
        },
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

    new_derived = [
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
    ]

    for rec in new_derived:
        rel = str(rec["relpath"])
        if rel in old_pins:
            old_b, old_sha = old_pins[rel]
            if (int(rec["bytes"]), str(rec["sha256"])) != (old_b, old_sha):
                print(f"Pin updated ({rel}): {old_sha[:12]}({old_b}B) -> {str(rec['sha256'])[:12]}({rec['bytes']}B)")
            else:
                print(f"Pin unchanged ({rel}): {old_sha[:12]}({old_b}B)")

    manifest = {
        "schema_version": 1,
        "year": YEAR,
        "source_authority": "New York Independent System Operator (NYISO) MIS Public CSV Archives",
        "source_base_url": "https://mis.nyiso.com/public/csv/",
        "derived_files": new_derived,
        "raw_sources": raw_records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Built {BIN_PATH} ({BIN_PATH.stat().st_size:,} bytes)")
    print(f"DST check: {dst_stats}")
    print(f"Wind stats: {wind_stats}")
    print(f"Imputations: load={load_imputed}, solar={solar_imputed}, wind={wind_imputed}")
    return verify_manifest(verify_raw=True)


if __name__ == "__main__":
    raise SystemExit(main())
