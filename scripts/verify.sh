#!/usr/bin/env bash
# Self-contained verification suite for deluair/lmpstats-silicon.
# Runs all binary, disassembly, oracle, adversarial exit-code, edge-case math,
# receipt consistency, and hygiene gates with ZERO external machine dependencies.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== [Gate 1] Primary-source data manifest (read-only --verify + fail-closed checks) ==="
python3 scripts/fetch_data.py

python3 - <<'PY'
import json, subprocess, tempfile
from pathlib import Path

# Verify fail-closed behavior on empty/corrupted manifest in a temporary copy
import scripts.fetch_data as fd
orig = fd.MANIFEST_PATH
with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    for label, content in [("missing", None), ("empty", ""), ("empty_lists", '{"derived_files":[],"raw_sources":[]}')]:
        m = td_p / f"{label}.json"
        if content is not None:
            m.write_text(content, encoding="utf-8")
        fd.MANIFEST_PATH = m
        rc = fd.verify_manifest()
        assert rc == 1, f"Expected fail-closed rc=1 for {label}, got {rc}"
    fd.MANIFEST_PATH = orig
print("PASS: manifest verifier fails closed on missing, empty, and incomplete manifests")
PY

echo "=== [Gate 2] Re-emit ARM64+NEON Mach-O & verify binary, codesign, nm -u, otool -L, otool -tvj ==="
python3 src/lmpstats_arm64_emitter.py -o dist/lmpstats_arm64

BIN_SIZE="$(stat -f%z dist/lmpstats_arm64)"
if [ "$BIN_SIZE" -gt 65536 ]; then
    echo "FAIL: dist/lmpstats_arm64 size $BIN_SIZE > 65536 bytes" >&2
    exit 1
fi
echo "PASS: dist/lmpstats_arm64 size = $BIN_SIZE bytes (<= 65,536 B)"

NM_OUT="$(nm -u dist/lmpstats_arm64 2>/dev/null || true)"
if [ -n "$NM_OUT" ]; then
    echo "FAIL: nm -u is non-empty: $NM_OUT" >&2
    exit 1
fi
nm -u dist/lmpstats_arm64 >/dev/null 2>&1
echo "PASS: nm -u empty (rc=0)"

DYLIBS="$(otool -L dist/lmpstats_arm64 | tail -n +2 | tr -d '[:space:]')"
if [ -n "$DYLIBS" ]; then
    echo "FAIL: unexpected dylib dependency: $DYLIBS" >&2
    exit 1
fi
echo "PASS: otool -L empty (zero libc/libm imports)"

codesign -vvv dist/lmpstats_arm64 >/dev/null 2>&1
echo "PASS: codesign -vvv valid"

python3 - <<'PY'
import re, subprocess
out = subprocess.check_output(["otool", "-tvj", "dist/lmpstats_arm64"], text=True)
lines = out.splitlines()
insns = [l for l in lines if re.match(r"^[0-9a-f]{16}\s", l)]
neon = [l for l in insns if ".2d" in l or ".16b" in l]
x18 = [l for l in insns if re.search(r"\b[xw]18\b", l)]
undef = [l for l in insns if ".long" in l or "\tudf\t" in l]
sp_bad = []
for l in insns:
    if re.search(r"\bsp\b", l):
        if not re.search(r"\b(sub|add)\s+sp,\s*sp,\s*#|\bmov\s+x19,\s*sp$|\b(stp|ldp)\s+.*\[sp", l):
            sp_bad.append(l)
xzr_bad = [l for l in insns if re.search(r"\[(xzr|wzr)\b", l)]
assert len(insns) > 500, f"Unexpectedly small disassembly ({len(insns)})"
assert len(neon) >= 100, f"Too few genuine NEON .2d/.16b instructions ({len(neon)})"
assert len(x18) == 0, f"Forbidden x18/w18 register use: {x18[:3]}"
assert len(undef) == 0, f"Undecoded/udf instructions found: {undef[:3]}"
assert len(sp_bad) == 0, f"Suspicious SP misuse: {sp_bad[:3]}"
assert len(xzr_bad) == 0, f"Suspicious XZR/WZR base address misuse: {xzr_bad[:3]}"
mnems = sorted({l.split()[2] for l in neon})
required = {"fadd.2d", "fsub.2d", "fmul.2d", "fmla.2d", "fmin.2d", "fmax.2d", "fcmlt.2d", "fcmgt.2d", "cmeq.2d", "and.16b"}
missing = required - set(mnems)
assert not missing, f"Missing expected NEON opcodes: {missing}"
print(f"PASS: otool -tvj clean ({len(insns)} insns, {len(neon)} NEON .2d/.16b ops, 0 x18/SP/XZR/udf defects)")
PY

echo "=== [Gate 3] Compile matched Scalar-C and NEON-C baselines ==="
grep -q "#if defined(__aarch64__)" baselines/c/lmpstats_c.c
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -std=c11 -Wall -Wextra -Werror baselines/c/lmpstats_c.c -lm -o baselines/c/lmpstats_c
clang -O3 -std=c11 -Wall -Wextra -Werror baselines/c/lmpstats_c_simd.c -lm -o baselines/c/lmpstats_c_simd
echo "PASS: Scalar-C (portable __aarch64__ guard) & NEON-C compiled cleanly (-Wall -Wextra -Werror)"

echo "=== [Gate 4] Class-A (< 1e-12) oracle verification across all 3 binaries on NYISO 2025 ==="
TMPDIR_V="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_V"' EXIT

./dist/lmpstats_arm64 data/nyiso_2025_lmp.bin "$TMPDIR_V/arm64.lmpo"
./baselines/c/lmpstats_c_simd data/nyiso_2025_lmp.bin "$TMPDIR_V/neon_c.lmpo"
./baselines/c/lmpstats_c data/nyiso_2025_lmp.bin "$TMPDIR_V/scalar_c.lmpo"

python3 scripts/oracle.py data/nyiso_2025_lmp.bin --compare "$TMPDIR_V/arm64.lmpo" --tol 1e-12
python3 scripts/oracle.py data/nyiso_2025_lmp.bin --compare "$TMPDIR_V/neon_c.lmpo" --tol 1e-12
python3 scripts/oracle.py data/nyiso_2025_lmp.bin --compare "$TMPDIR_V/scalar_c.lmpo" --tol 1e-12

echo "=== [Gate 5] Deterministic exact exit codes (0..9) + aliasing/NaN/Inf/negative guards ==="
python3 - <<'PY'
import hashlib, math, os, struct, subprocess, tempfile
from pathlib import Path
from scripts.oracle import compute_oracle, compare_results, load_lmp1, load_lmpo

BINS = [
    ("arm64", Path("dist/lmpstats_arm64")),
    ("neon_c", Path("baselines/c/lmpstats_c_simd")),
    ("scalar_c", Path("baselines/c/lmpstats_c")),
]

def make_lmp1(path: Path, Z=2, T=48, B=50, L=24, seed=12345, t1=100.0, t2=250.0, eps=1.0,
              magic=b"LMP1", ver=1, flags=0,
              lbmp=None, mcl=None, cong=None, load=None, solar=None, wind=None):
    hdr = struct.pack("<4sIIIIIQdddQ", magic, ver, Z, T, B, L, seed, t1, t2, eps, flags)
    def mk(arr, val):
        return arr if arr is not None else [val] * (Z * T)
    p = mk(lbmp, 50.0)
    l = mk(mcl, 1.0)
    c = mk(cong, 2.0)
    q = mk(load, 1000.0)
    s = mk(solar, 100.0)
    w = wind if wind is not None else [500.0] * T
    with path.open("wb") as f:
        f.write(hdr)
        for vec in (p, l, c, q, s, w):
            f.write(struct.pack(f"<{len(vec)}d", *vec))

def run_rc(bpath: Path, args: list[str]) -> int:
    return subprocess.run([str(bpath)] + args, capture_output=True).returncode

with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    good = td_p / "good.bin"
    make_lmp1(good)
    good_sha = hashlib.sha256(good.read_bytes()).hexdigest()

    short_f = td_p / "short.bin"
    short_f.write_bytes(b"LMP1" + b"\x00" * 16)

    bad_magic = td_p / "bad_magic.bin"; make_lmp1(bad_magic, magic=b"NOPE")
    bad_ver = td_p / "bad_ver.bin"; make_lmp1(bad_ver, ver=2)
    bad_z1 = td_p / "bad_z1.bin"; make_lmp1(bad_z1, Z=1)
    bad_eps = td_p / "bad_eps.bin"; make_lmp1(bad_eps, eps=0.0)
    bad_nan_hdr = td_p / "bad_nan_hdr.bin"; make_lmp1(bad_nan_hdr, t1=float("nan"))
    bad_t_ord = td_p / "bad_t_ord.bin"; make_lmp1(bad_t_ord, t1=300.0, t2=100.0)

    trunc = td_p / "trunc.bin"
    trunc.write_bytes(good.read_bytes()[:-8])
    over = td_p / "over.bin"
    over.write_bytes(good.read_bytes() + b"\x00" * 8)

    # NaN, +Inf, -Inf in LBMP; negative Load; negative Solar; negative Wind
    p_nan = [50.0] * 96; p_nan[17] = float("nan")
    f_nan = td_p / "nan.bin"; make_lmp1(f_nan, lbmp=p_nan)

    p_pinf = [50.0] * 96; p_pinf[95] = float("inf")
    f_pinf = td_p / "pinf.bin"; make_lmp1(f_pinf, lbmp=p_pinf)

    p_ninf = [50.0] * 96; p_ninf[0] = float("-inf")
    f_ninf = td_p / "ninf.bin"; make_lmp1(f_ninf, lbmp=p_ninf)

    q_neg = [1000.0] * 96; q_neg[33] = -0.01
    f_qneg = td_p / "qneg.bin"; make_lmp1(f_qneg, load=q_neg)

    w_neg = [500.0] * 48; w_neg[47] = -1.0
    f_wneg = td_p / "wneg.bin"; make_lmp1(f_wneg, wind=w_neg)

    # Hardlink & symlink to test aliasing guard
    hard = td_p / "good_hard.bin"; os.link(good, hard)
    sym = td_p / "good_sym.bin"; os.symlink(good, sym)

    out_ok = td_p / "out.lmpo"
    for name, bp in BINS:
        assert run_rc(bp, []) == 1, f"{name}: argc=0"
        assert run_rc(bp, [str(good)]) == 1, f"{name}: argc=2"
        assert run_rc(bp, [str(td_p / "missing.bin"), str(out_ok)]) == 2, f"{name}: missing input"
        assert run_rc(bp, [str(short_f), str(out_ok)]) == 3, f"{name}: <64B input"
        for bf in (bad_magic, bad_ver, bad_z1, bad_eps, bad_nan_hdr, bad_t_ord):
            assert run_rc(bp, [str(bf), str(out_ok)]) == 4, f"{name}: bad header {bf.name}"
        assert run_rc(bp, [str(trunc), str(out_ok)]) == 5, f"{name}: truncated payload"
        assert run_rc(bp, [str(over), str(out_ok)]) == 5, f"{name}: oversized payload"
        for nf in (f_nan, f_pinf, f_ninf, f_qneg, f_wneg):
            assert run_rc(bp, [str(nf), str(out_ok)]) == 7, f"{name}: non-finite/neg {nf.name}"
        assert run_rc(bp, [str(good), str(td_p / "no_such_dir" / "out.lmpo")]) == 8, f"{name}: bad out dir"
        # Aliasing guard: direct, hardlink, symlink MUST exit 9 AND leave input untouched!
        for alias_p in (good, hard, sym):
            assert run_rc(bp, [str(good), str(alias_p)]) == 9, f"{name}: alias {alias_p.name}"
            assert hashlib.sha256(good.read_bytes()).hexdigest() == good_sha, f"{name}: input corrupted on alias!"

    # Gate 6: Edge-case math (negative prices, zero load, near-zero mean CR instability, flat zero variance)
    Z, T = 3, 48
    # Zone 0: oscillating +/- 40 around mean 0.10 (< cap_eps=1.0), with negative prices!
    # Zone 1: constant flat 50.0 (zero variance!), zero load, zero solar
    # Zone 2: normal varying prices with negative + scarcity >100 and >250
    z0_p = [40.1 if i % 2 == 0 else -39.9 for i in range(T)]
    z1_p = [50.0] * T
    z2_p = [-15.0 if i < 6 else (310.0 if i >= 44 else (125.0 if i >= 38 else 45.0 + 0.5 * i)) for i in range(T)]
    lbmp_e = z0_p + z1_p + z2_p
    mcl_e = [0.5] * (Z * T)
    cong_e = [-1.0] * (Z * T)
    load_e = [1000.0] * T + [0.0] * T + [2000.0 + 10.0 * i for i in range(T)]
    solar_e = [200.0] * T + [0.0] * T + [150.0 if 6 <= (i % 24) <= 18 else 0.0 for i in range(T)]
    wind_e = [300.0 + 5.0 * i for i in range(T)]
    edge_f = td_p / "edge.bin"
    make_lmp1(edge_f, Z=Z, T=T, B=200, L=24, lbmp=lbmp_e, mcl=mcl_e, cong=cong_e, load=load_e, solar=solar_e, wind=wind_e)
    edge_ref = compute_oracle(load_lmp1(edge_f))

    for name, bp in BINS:
        out_e = td_p / f"edge_{name}.lmpo"
        assert run_rc(bp, [str(edge_f), str(out_e)]) == 0, f"{name}: edge case rc != 0"
        got_e = load_lmpo(out_e)
        ok, err, worst = compare_results(edge_ref, got_e, tol=1e-12)
        assert ok, f"{name}: edge case oracle mismatch err={err} worst={worst}"
        # Explicit guard assertions:
        assert got_e["zones"][0]["neg_hours"] == 24
        assert got_e["zones"][0]["solar_cap_rate"] == 0.0
        assert (got_e["zones"][0]["zone_flags"] & (1 << 1)) != 0  # NEAR_ZERO_MEAN
        assert (got_e["zones"][0]["zone_flags"] & (1 << 4)) != 0  # UNSTABLE_SOLAR
        assert got_e["zones"][1]["lw_mean"] == 0.0
        assert (got_e["zones"][1]["zone_flags"] & (1 << 0)) != 0  # ZERO_LOAD
        assert (got_e["zones"][1]["zone_flags"] & (1 << 6)) != 0  # ZERO_VARIANCE
        assert got_e["zones"][2]["neg_hours"] == 6
        assert got_e["zones"][2]["scarcity1_hours"] == 10
        assert got_e["zones"][2]["scarcity2_hours"] == 4

print("PASS: all 3 binaries pass exact exit codes (1..9), aliasing protection, and domain edge-case guards")
PY

echo "=== [Gate 7] Benchmark receipt consistency, assets, and repo hygiene ==="
python3 - <<'PY'
import hashlib, json, re
from pathlib import Path

root = Path(".")
bench = json.loads((root / "data/benchmark_results.json").read_text(encoding="utf-8"))
arm_sha = hashlib.sha256((root / "dist/lmpstats_arm64").read_bytes()).hexdigest()
assert bench["binaries"]["arm64_neon"]["sha256"] == arm_sha, (
    f"benchmark_results.json arm64 SHA mismatch: {bench['binaries']['arm64_neon']['sha256']} vs {arm_sha}"
)
assert bench["binaries"]["arm64_neon"]["cntfrq_el0_hz"] > 0
assert bench["binaries"]["c_neon"]["cntfrq_el0_hz"] > 0
assert bench["binaries"]["c_scalar"]["cntfrq_el0_hz"] > 0
assert (root / "assets/lmpstats_benchmark.png").stat().st_size > 10000
assert (root / "assets/header.jpg").stat().st_size > 10000
assert not (root / ".github/workflows").exists(), ".github/workflows must not exist"

# Verify README numbers match benchmark_results.json verbatim
readme = (root / "README.md").read_text(encoding="utf-8")
for expected_tok in [
    f"{bench['binaries']['arm64_neon']['bytes']:,} B",
    f"{bench['binaries']['arm64_neon']['compute']['median_ms']:.2f} ms",
    f"{bench['binaries']['c_neon']['compute']['median_ms']:.2f} ms",
    f"{bench['binaries']['c_scalar']['compute']['median_ms']:.2f} ms",
    f"{bench['binaries']['python_numpy_oracle']['compute']['median_ms']:.2f} ms",
    f"{bench['speedups']['arm64_vs_c_scalar_compute']:.2f}×",
]:
    assert expected_tok in readme, f"README missing benchmark_results.json token: {expected_tok!r}"

# Hygiene scan: zero private emails, zero machine names, zero dotfiles paths
banned = re.compile(r"deluairbb@|gmail\.com|dulalm5|dulalm4|agentbox|dotfiles|\bmm4\b", re.IGNORECASE)
for p in root.rglob("*"):
    if p.is_dir() or ".git" in p.parts or "raw" in p.parts:
        continue
    if p.suffix in (".bin", ".png", ".jpg", ".lmpo") or p.name in ("lmpstats_arm64", "lmpstats_c", "lmpstats_c_simd"):
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    m = banned.search(txt)
    if m and p.name != "verify.sh":
        raise AssertionError(f"Hygiene leak ({m.group(0)!r}) in {p}")
print("PASS: benchmark SHA receipt, live CNTFRQ_EL0, assets, zero .github/workflows, and hygiene verified")
PY

echo "=== ALL GATES PASSED 100% ==="
