#!/usr/bin/env bash
# Build, verify, symbol-audit, and package a portable prebuilt D500-CrossFire
# Linux release bundle ready for GitHub Releases or offline distribution.
#
#   ./scripts/package-release.sh [--version v2.3.1] [--out-dir dist]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
OUT_DIR="$ROOT/dist"
VERSION=""
BUILD_DIR="$ROOT/build-portable"
MAX_GLIBC_MINOR="${CF_MAX_GLIBC_MINOR:-35}"

while [ $# -gt 0 ]; do
    case "$1" in
        --version) VERSION="${2:-}"; shift 2 ;;
        --out-dir) OUT_DIR="${2:-}"; shift 2 ;;
        --build-dir) BUILD_DIR="${2:-}"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--version vX.Y.Z] [--out-dir dist]"
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [ -z "$VERSION" ]; then
    CMAKE_VER="$(sed -n 's/^project(d500-crossfire[[:space:]]\+VERSION[[:space:]]\+\([0-9.]\+\).*/\1/p' "$ROOT/CMakeLists.txt" | head -1)"
    VERSION="v${CMAKE_VER:-2.3.1}"
fi
case "$VERSION" in
    v*) ;;
    *)  VERSION="v$VERSION" ;;
esac

ARCH="$(uname -m)"
case "$ARCH" in
    x86_64|amd64) ARCH="x86_64" ;;
    aarch64|arm64) ARCH="aarch64" ;;
esac

JOBS="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"

printf '\033[1m==> [1/4] Building portable %s release (%s)\033[0m\n' "$ARCH" "$VERSION"
rm -rf "$BUILD_DIR"
cmake -S "$ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCF_PORTABLE_BINARY=ON \
    -DBUILD_BENCH=ON \
    -DBUILD_TESTING=ON
cmake --build "$BUILD_DIR" -j"$JOBS"

printf '\033[1m==> [2/4] Running synchronization & unit test suite\033[0m\n'
ctest --test-dir "$BUILD_DIR" --output-on-failure

SO="$BUILD_DIR/libvulkan_d500_crossfire.so"
[ -f "$SO" ] || { echo "ERROR: Missing $SO" >&2; exit 1; }

printf '\033[1m==> [3/4] Auditing portable ELF linkage & symbol versions\033[0m\n'
if command -v objdump >/dev/null 2>&1; then
    if objdump -p "$SO" | grep -q 'libstdc++\.so'; then
        echo "WARN: libstdc++.so is dynamically linked (static libstdc++ PIC unavailable on builder)" >&2
    else
        echo "  ok   zero dynamic libstdc++.so / GLIBCXX runtime coupling"
    fi
    bad_glibc="$(objdump -T "$SO" | sed -n 's/.*(GLIBC_2\.\([0-9]\+\)).*/\1/p' | sort -nu | awk -v m="$MAX_GLIBC_MINOR" '$1 > m {print "GLIBC_2." $1}')"
    if [ -n "$bad_glibc" ]; then
        echo "ERROR: Binary requires newer glibc symbols than GLIBC_2.${MAX_GLIBC_MINOR}:" >&2
        echo "$bad_glibc" >&2
        exit 1
    fi
    max_glibc="$(objdump -T "$SO" | sed -n 's/.*(GLIBC_2\.\([0-9]\+\)).*/\1/p' | sort -nu | tail -1)"
    echo "  ok   maximum glibc symbol version: GLIBC_2.${max_glibc:-14} (limit <= GLIBC_2.${MAX_GLIBC_MINOR})"
fi

printf '\033[1m==> [4/4] Staging & packaging release archive\033[0m\n'
STAGE_PARENT="$(mktemp -d)"
trap 'rm -rf "$STAGE_PARENT"' EXIT
PKG_DIR_NAME="d500-crossfire-${VERSION}-linux-${ARCH}"
STAGE="$STAGE_PARENT/$PKG_DIR_NAME"

mkdir -p "$STAGE/lib" "$STAGE/bin" "$STAGE/share/d500-crossfire" "$STAGE/scripts"
cp -f "$SO" "$STAGE/lib/libvulkan_d500_crossfire.so"
if command -v strip >/dev/null 2>&1; then
    strip --strip-unneeded "$STAGE/lib/libvulkan_d500_crossfire.so" || true
fi
chmod 0755 "$STAGE/lib/libvulkan_d500_crossfire.so"

if [ -f "$BUILD_DIR/cf-bench" ]; then
    cp -f "$BUILD_DIR/cf-bench" "$STAGE/bin/cf-bench"
    command -v strip >/dev/null 2>&1 && strip --strip-unneeded "$STAGE/bin/cf-bench" || true
    chmod 0755 "$STAGE/bin/cf-bench"
    cp -f "$BUILD_DIR/shader.vert.spv" "$BUILD_DIR/shader.frag.spv" "$STAGE/share/d500-crossfire/"
fi

cp -f "$ROOT/d500_crossfire_icd.json.in" "$ROOT/README.md" "$ROOT/LICENSE" "$STAGE/"
cp -f "$ROOT/d500_crossfire_icd.json.in" "$STAGE/share/d500-crossfire/"

for s in install.sh d500-cf d500-cf-run d500-cf-gl d500-cf-doctor detect_radv_icd.py; do
    if [ -f "$ROOT/scripts/$s" ]; then
        cp -f "$ROOT/scripts/$s" "$STAGE/scripts/$s"
        chmod 0755 "$STAGE/scripts/$s"
    fi
done
# Provide top-level ./install.sh convenience entrypoint inside extracted tarball
cat > "$STAGE/install.sh" <<'EOF'
#!/usr/bin/env bash
exec "$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)/scripts/install.sh" "$@"
EOF
chmod 0755 "$STAGE/install.sh"

cat > "$STAGE/VERSION" <<EOF
VERSION=$VERSION
ARCH=$ARCH
PORTABLE=1
EOF

mkdir -p "$OUT_DIR"
VERSIONED_TAR="$OUT_DIR/d500-crossfire-${VERSION}-linux-${ARCH}.tar.gz"
LATEST_TAR="$OUT_DIR/d500-crossfire-linux-${ARCH}.tar.gz"

tar -C "$STAGE_PARENT" -czf "$VERSIONED_TAR" "$PKG_DIR_NAME"
cp -f "$VERSIONED_TAR" "$LATEST_TAR"
cp -f "$ROOT/scripts/install.sh" "$OUT_DIR/install.sh"
chmod 0755 "$OUT_DIR/install.sh"

(
    cd "$OUT_DIR"
    sha256sum \
        "$(basename "$VERSIONED_TAR")" \
        "$(basename "$LATEST_TAR")" \
        "install.sh" > SHA256SUMS
)

echo ""
echo "Release artifacts ready in $OUT_DIR:"
ls -lh "$VERSIONED_TAR" "$LATEST_TAR" "$OUT_DIR/install.sh" "$OUT_DIR/SHA256SUMS"
cat "$OUT_DIR/SHA256SUMS"
