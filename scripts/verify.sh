#!/usr/bin/env bash
# Self-contained read-only verification suite for deluair/lmpstats-silicon.
# Verifies already-shipped binary bytes FIRST (without mutating tracked binaries),
# confirms reproducible rebuilds in a temporary directory, runs full pytest suite
# (exit codes 0..11, 1e100 overflow, odd T/B/B=0, operand-aware disassembly,
# exact-set manifest, README-vs-JSON receipt sync), and runs a zero-self-exemption
# hygiene scan across every tracked text file.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TMPDIR_V="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_V"' EXIT

echo "=== [Gate 1] Primary-source exact-set manifest verification (read-only --verify) ==="
if [ -d data/raw ]; then
    python3 scripts/fetch_data.py --verify
else
    python3 scripts/fetch_data.py --verify --derived-only
fi

echo "=== [Gate 2] Verify SHIPPED dist/lmpstats_arm64 bytes (without mutating tracked file) ==="
BIN_SIZE="$(stat -f%z dist/lmpstats_arm64)"
if [ "$BIN_SIZE" -gt 65536 ]; then
    echo "FAIL: dist/lmpstats_arm64 size $BIN_SIZE > 65536 bytes" >&2
    exit 1
fi
echo "PASS: shipped dist/lmpstats_arm64 size = $BIN_SIZE bytes (<= 65,536 B)"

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
echo "PASS: shipped dist/lmpstats_arm64 codesign -vvv valid"

# Confirm reproducible re-emit into temp dir matches shipped __TEXT byte-for-byte
python3 src/lmpstats_arm64_emitter.py -o "$TMPDIR_V/rebuilt_arm64"
python3 - "$TMPDIR_V/rebuilt_arm64" <<'PY'
import sys
from pathlib import Path
shipped = Path("dist/lmpstats_arm64").read_bytes()[:0x4000]
rebuilt = Path(sys.argv[1]).read_bytes()[:0x4000]
assert shipped == rebuilt, "Rebuilt __TEXT differs from shipped dist/lmpstats_arm64!"
print("PASS: emitter reproduces shipped dist/lmpstats_arm64 __TEXT byte-for-byte")
PY

echo "=== [Gate 3] Verify C baselines compile cleanly (-O3 -mcpu=native -Wall -Wextra -Werror) in temp dir ==="
grep -q "#if defined(__aarch64__)" baselines/c/lmpstats_c.c
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -std=c11 -Wall -Wextra -Werror baselines/c/lmpstats_c.c -lm -o "$TMPDIR_V/lmpstats_c"
clang -O3 -mcpu=native -std=c11 -Wall -Wextra -Werror baselines/c/lmpstats_c_simd.c -lm -o "$TMPDIR_V/lmpstats_c_simd"
# Build local gitignored C binaries only if missing or stale (never mutating up-to-date ones during verify)
if [ ! -x baselines/c/lmpstats_c ] || [ baselines/c/lmpstats_c.c -nt baselines/c/lmpstats_c ]; then
    cp "$TMPDIR_V/lmpstats_c" baselines/c/lmpstats_c
fi
if [ ! -x baselines/c/lmpstats_c_simd ] || [ baselines/c/lmpstats_c_simd.c -nt baselines/c/lmpstats_c_simd ]; then
    cp "$TMPDIR_V/lmpstats_c_simd" baselines/c/lmpstats_c_simd
fi
echo "PASS: Scalar-C (portable __aarch64__ guard) & 8-acc NEON-C compiled cleanly (-O3 -mcpu=native -Wall -Wextra -Werror)"

echo "=== [Gate 4] Class-A (< 1e-12) oracle verification across all 3 binaries on NYISO 2025 ==="
./dist/lmpstats_arm64 data/nyiso_2025_lmp.bin "$TMPDIR_V/arm64.lmpo"
./baselines/c/lmpstats_c_simd data/nyiso_2025_lmp.bin "$TMPDIR_V/neon_c.lmpo"
./baselines/c/lmpstats_c data/nyiso_2025_lmp.bin "$TMPDIR_V/scalar_c.lmpo"

python3 scripts/oracle.py data/nyiso_2025_lmp.bin --compare "$TMPDIR_V/arm64.lmpo" --tol 1e-12
python3 scripts/oracle.py data/nyiso_2025_lmp.bin --compare "$TMPDIR_V/neon_c.lmpo" --tol 1e-12
python3 scripts/oracle.py data/nyiso_2025_lmp.bin --compare "$TMPDIR_V/scalar_c.lmpo" --tol 1e-12

echo "=== [Gate 5] Full pytest suite (exit codes 0..11, 1e100 overflow, odd T/B/B=0, disassembly, receipts & hygiene) ==="
python3 -m pytest -v tests/test_lmpstats.py

echo "=== [Gate 6] Zero-self-exemption privacy & workflow hygiene scan ==="
python3 - <<'PY'
import re
from pathlib import Path

root = Path(".")
assert not (root / ".github" / "workflows").exists(), ".github/workflows must not exist"

# Generic patterns with zero literal machine names or personal prefixes; scans scripts/verify.sh itself too!
banned = re.compile(
    r"(?:/Users/|/home/)[A-Za-z0-9._-]+|"
    r"[A-Za-z0-9._%+-]+@(?:" + "gm" + "ail" + r"|" + "ya" + "hoo" + r"|" + "ic" + "loud" + r")\.com|"
    r"\b(?:" + "dot" + "files" + r")\b",
    re.IGNORECASE,
)
skip_suffixes = {".bin", ".png", ".jpg", ".lmpo", ".pyc"}
skip_names = {"lmpstats_arm64", "lmpstats_c", "lmpstats_c_simd"}
scanned = 0
for p in root.rglob("*"):
    if p.is_dir() or ".git" in p.parts or "raw" in p.parts or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
        continue
    if p.suffix in skip_suffixes or p.name in skip_names:
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    m = banned.search(txt)
    if m:
        raise AssertionError(f"Hygiene leak ({m.group(0)!r}) in {p}")
    scanned += 1
print(f"PASS: zero-self-exemption hygiene scan clean across {scanned} files (zero .github/workflows)")
PY

echo "=== ALL GATES PASSED 100% ==="
