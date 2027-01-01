#!/usr/bin/env bash
# D500-CrossFire cross-distro one-command setup.
#
#   ./scripts/install.sh                 build, verify, and enable for this user
#   ./scripts/install.sh --install-deps  auto-install distro packages, then build & enable
#   ./scripts/install.sh --print-deps    print detected distro package command and exit
#   ./scripts/install.sh --uninstall     remove user session wiring (keeps the build)
#   ./scripts/install.sh --check         build and verify only, change nothing
#   ./scripts/install.sh --force         proceed even if the GPU topology looks wrong
#
# Never needs root unless --install-deps is requested.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
chmod +x "$ROOT/scripts/detect_radv_icd.py" "$ROOT/scripts/d500-cf-run" "$ROOT/scripts/d500-cf-gl" "$ROOT/scripts/d500-cf-doctor" 2>/dev/null || true

MODE=install
FORCE=0
INSTALL_DEPS=0
for a in "$@"; do
    case "$a" in
        --uninstall)    MODE=uninstall ;;
        --check)        MODE=check ;;
        --print-deps)   MODE=print_deps ;;
        --install-deps) INSTALL_DEPS=1 ;;
        --force)        FORCE=1 ;;
        -h|--help)      sed -n '2,12p' "${BASH_SOURCE[0]:-$0}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $a (try --help)" >&2; exit 2 ;;
    esac
done

say()   { printf '  %s\n' "$*"; }
ok()    { printf '  \033[32mok\033[0m   %s\n' "$*"; }
warn()  { printf '  \033[33mwarn\033[0m %s\n' "$*"; }
die()   { printf '  \033[31mfail\033[0m %s\n' "$*" >&2; exit 1; }
head_() { printf '\n\033[1m%s\033[0m\n' "$*"; }

# --------------------------------------------------------- distro auto-detection
DISTRO_ID="unknown"
DISTRO_LIKE=""
DISTRO_NAME="Linux"
if [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    DISTRO_ID="${ID:-unknown}"
    DISTRO_LIKE="${ID_LIKE:-}"
    DISTRO_NAME="${PRETTY_NAME:-${NAME:-Linux}}"
fi

PRIV_CMD=""
if [ "$(id -u)" -eq 0 ]; then
    PRIV_CMD=""
elif command -v sudo >/dev/null 2>&1; then
    PRIV_CMD="sudo"
elif command -v doas >/dev/null 2>&1; then
    PRIV_CMD="doas"
else
    PRIV_CMD="sudo"
fi

detect_distro_family() {
    local tags=" ${DISTRO_ID} ${DISTRO_LIKE} "
    if [ "$DISTRO_ID" = "nixos" ] || command -v nixos-version >/dev/null 2>&1; then
        echo "nixos"; return
    fi
    if [ -e /run/ostree-booted ] && command -v rpm-ostree >/dev/null 2>&1; then
        echo "ostree-fedora"; return
    fi
    case "$tags" in
        *" arch "*|*" cachyos "*|*" endeavouros "*|*" manjaro "*|*" garuda "*|*" artix "*|*" omarchy "*)
            echo "arch"; return ;;
        *" debian "*|*" ubuntu "*|*" linuxmint "*|*" pop "*|*" zorin "*|*" elementary "*|*" kali "*)
            echo "debian"; return ;;
        *" fedora "*|*" rhel "*|*" centos "*|*" almalinux "*|*" rocky "*|*" nobara "*|*" ultramarine "*)
            echo "fedora"; return ;;
        *" opensuse "*|*" suse "*|*" sles "*)
            echo "suse"; return ;;
        *" void "*)
            echo "void"; return ;;
        *" gentoo "*)
            echo "gentoo"; return ;;
        *" alpine "*|*" chimera "*)
            echo "alpine"; return ;;
        *" solus "*)
            echo "solus"; return ;;
    esac
    if command -v pacman >/dev/null 2>&1; then echo "arch"
    elif command -v apt-get >/dev/null 2>&1; then echo "debian"
    elif command -v dnf >/dev/null 2>&1; then echo "fedora"
    elif command -v zypper >/dev/null 2>&1; then echo "suse"
    elif command -v xbps-install >/dev/null 2>&1; then echo "void"
    elif command -v emerge >/dev/null 2>&1; then echo "gentoo"
    elif command -v apk >/dev/null 2>&1; then echo "alpine"
    elif command -v eopkg >/dev/null 2>&1; then echo "solus"
    else echo "generic"
    fi
}

FAMILY="$(detect_distro_family)"

distro_dep_hint() {
    local p="${PRIV_CMD:+$PRIV_CMD }"
    case "$FAMILY" in
        arch)
            echo "${p}pacman -S --needed base-devel cmake python pkgconf libdrm vulkan-icd-loader vulkan-radeon shaderc libxcb vulkan-tools"
            ;;
        debian)
            echo "${p}apt-get update && ${p}apt-get install -y build-essential cmake pkg-config python3 git libdrm-dev libvulkan1 libvulkan-dev mesa-vulkan-drivers glslang-tools libxcb1-dev vulkan-tools"
            ;;
        fedora)
            echo "${p}dnf install -y gcc-c++ make cmake pkgconf-pkg-config python3 git libdrm-devel vulkan-loader vulkan-loader-devel vulkan-headers mesa-vulkan-drivers glslang libxcb-devel vulkan-tools"
            ;;
        ostree-fedora)
            echo "distrobox create -n cf-build --image fedora:latest && distrobox enter cf-build -- ./scripts/install.sh --install-deps --check   # (then run ./scripts/install.sh on the host)"
            ;;
        suse)
            echo "${p}zypper install -y gcc-c++ make cmake pkg-config python3 git libdrm-devel libvulkan1 vulkan-devel libvulkan_radeon glslang-devel libxcb-devel vulkan-tools"
            ;;
        void)
            echo "${p}xbps-install -Sy base-devel cmake pkg-config python3 git libdrm-devel vulkan-loader vulkan-headers mesa-vulkan-radeon shaderc glslang libxcb-devel Vulkan-Tools"
            ;;
        gentoo)
            echo "${p}emerge --noreplace dev-build/cmake dev-util/pkgconf dev-lang/python x11-libs/libdrm media-libs/vulkan-loader dev-util/vulkan-headers media-libs/mesa dev-util/glslang x11-libs/libxcb dev-util/vulkan-tools"
            ;;
        alpine)
            echo "${p}apk add build-base linux-headers cmake pkgconf python3 git libdrm-dev vulkan-loader-dev vulkan-headers mesa-vulkan-ati glslang libxcb-dev vulkan-tools"
            ;;
        solus)
            echo "${p}eopkg install -c system.devel && ${p}eopkg install -y cmake pkg-config python3 git libdrm-devel vulkan vulkan-devel vulkan-headers mesalib glslang libxcb-devel vulkan-tools"
            ;;
        nixos)
            echo "nix-shell \"$ROOT/shell.nix\" --run \"./scripts/install.sh\""
            ;;
        *)
            echo "Install C++20 compiler (g++/clang++), cmake (>=3.16), python3, pkg-config, libdrm (with amdgpu headers), Vulkan loader, and Mesa RADV (vulkan-radeon / mesa-vulkan-drivers)"
            ;;
    esac
}

distro_32bit_hint() {
    local p="${PRIV_CMD:+$PRIV_CMD }"
    case "$FAMILY" in
        arch)   echo "${p}pacman -S --needed lib32-vulkan-radeon  (requires [multilib] enabled in /etc/pacman.conf)" ;;
        debian) echo "${p}dpkg --add-architecture i386 && ${p}apt-get update && ${p}apt-get install -y mesa-vulkan-drivers:i386" ;;
        fedora) echo "${p}dnf install -y mesa-vulkan-drivers.i686" ;;
        suse)   echo "${p}zypper install -y libvulkan_radeon-32bit" ;;
        void)   echo "${p}xbps-install -Sy void-repo-multilib && ${p}xbps-install -Sy mesa-vulkan-radeon-32bit" ;;
        gentoo) echo "Enable ABI_X86=\"64 32\" (abi_x86_32) on media-libs/mesa and media-libs/vulkan-loader" ;;
        nixos)  echo "Set hardware.graphics.enable32Bit = true; in configuration.nix" ;;
        *)      echo "Install your distro's 32-bit Mesa RADV package if you run 32-bit Steam/Wine games" ;;
    esac
}

run_install_deps() {
    head_ "0/5  Installing packages for $DISTRO_NAME ($FAMILY)"
    local p=()
    [ -n "$PRIV_CMD" ] && p=("$PRIV_CMD")
    case "$FAMILY" in
        arch)
            "${p[@]}" pacman -S --needed base-devel cmake python pkgconf libdrm vulkan-icd-loader vulkan-radeon shaderc libxcb vulkan-tools
            if grep -Eq '^[[:space:]]*\[multilib\]' /etc/pacman.conf 2>/dev/null; then
                "${p[@]}" pacman -S --needed lib32-vulkan-radeon || warn "optional lib32-vulkan-radeon skipped"
            fi
            ;;
        debian)
            "${p[@]}" apt-get update
            "${p[@]}" apt-get install -y build-essential cmake pkg-config python3 git libdrm-dev libvulkan1 libvulkan-dev mesa-vulkan-drivers glslang-tools libxcb1-dev vulkan-tools
            if dpkg --print-foreign-architectures 2>/dev/null | grep -qx 'i386'; then
                "${p[@]}" apt-get install -y mesa-vulkan-drivers:i386 || warn "optional mesa-vulkan-drivers:i386 skipped"
            fi
            ;;
        fedora)
            "${p[@]}" dnf install -y gcc-c++ make cmake pkgconf-pkg-config python3 git libdrm-devel vulkan-loader vulkan-loader-devel vulkan-headers mesa-vulkan-drivers glslang libxcb-devel vulkan-tools
            "${p[@]}" dnf install -y mesa-vulkan-drivers.i686 || warn "optional mesa-vulkan-drivers.i686 skipped"
            ;;
        suse)
            "${p[@]}" zypper install -y gcc-c++ make cmake pkg-config python3 git libdrm-devel libvulkan1 vulkan-devel libvulkan_radeon glslang-devel libxcb-devel vulkan-tools
            "${p[@]}" zypper install -y libvulkan_radeon-32bit || warn "optional libvulkan_radeon-32bit skipped"
            ;;
        void)
            "${p[@]}" xbps-install -Sy base-devel cmake pkg-config python3 git libdrm-devel vulkan-loader vulkan-headers mesa-vulkan-radeon glslang libxcb-devel Vulkan-Tools
            ;;
        gentoo)
            "${p[@]}" emerge --noreplace dev-build/cmake dev-util/pkgconf dev-lang/python x11-libs/libdrm media-libs/vulkan-loader dev-util/vulkan-headers media-libs/mesa dev-util/glslang x11-libs/libxcb dev-util/vulkan-tools
            ;;
        alpine)
            "${p[@]}" apk add build-base linux-headers cmake pkgconf python3 git libdrm-dev vulkan-loader-dev vulkan-headers mesa-vulkan-ati glslang libxcb-dev vulkan-tools
            ;;
        solus)
            "${p[@]}" eopkg install -c system.devel
            "${p[@]}" eopkg install -y cmake pkg-config python3 git libdrm-devel vulkan vulkan-devel vulkan-headers mesalib glslang libxcb-devel vulkan-tools
            ;;
        ostree-fedora|nixos|*)
            die "automatic --install-deps is not supported on '$FAMILY'; run instead: $(distro_dep_hint)"
            ;;
    esac
}

if [ "$MODE" = print_deps ]; then
    printf 'Detected system: %s (family: %s)\n' "$DISTRO_NAME" "$FAMILY"
    printf 'Build & runtime packages:\n  %s\n' "$(distro_dep_hint)"
    printf 'Optional 32-bit RADV fallback:\n  %s\n' "$(distro_32bit_hint)"
    exit 0
fi

# ------------------------------------------------------- session wiring helpers
MARKER_BEGIN="# >>> d500-crossfire >>>"
MARKER_END="# <<< d500-crossfire <<<"

strip_marker_block() {
    local file="$1"
    [ -f "$file" ] || return 0
    grep -qF "$MARKER_BEGIN" "$file" 2>/dev/null || return 0
    python3 - "$file" "$MARKER_BEGIN" "$MARKER_END" <<'PY' || sed -i "/^${MARKER_BEGIN}$/,/^${MARKER_END}$/d" "$file"
import sys
path, b, e = sys.argv[1], sys.argv[2], sys.argv[3]
lines = open(path, "r", encoding="utf-8").splitlines(True)
out, skip = [], False
for ln in lines:
    s = ln.strip()
    if s == b:
        skip = True
        continue
    if skip and s == e:
        skip = False
        continue
    if not skip:
        out.append(ln)
open(path, "w", encoding="utf-8").writelines(out)
PY
    ok "cleaned block from $file"
}

upsert_marker_block() {
    local file="$1" snippet_path="$2"
    mkdir -p "$(dirname "$file")"
    [ -f "$file" ] || : > "$file"
    strip_marker_block "$file" >/dev/null 2>&1 || true
    cat >> "$file" <<EOF
$MARKER_BEGIN
[ -r "$snippet_path" ] && . "$snippet_path"
$MARKER_END
EOF
    ok "wired $file -> $snippet_path"
}

# ------------------------------------------------------------------ uninstall
if [ "$MODE" = uninstall ]; then
    removed=0
    for f in \
        "$HOME/.config/uwsm/env.d/50-d500-crossfire" \
        "$HOME/.config/environment.d/50-d500-crossfire.conf" \
        "$HOME/.config/plasma-workspace/env/50-d500-crossfire.sh" \
        "$HOME/.config/d500-crossfire/env.sh"; do
        if [ -e "$f" ]; then
            rm -f "$f"
            ok "removed $f"
            removed=1
        fi
    done
    rmdir "$HOME/.config/d500-crossfire" 2>/dev/null || true
    for rc in "$HOME/.xsessionrc" "$HOME/.profile"; do
        if [ -f "$rc" ] && grep -qF "$MARKER_BEGIN" "$rc" 2>/dev/null; then
            strip_marker_block "$rc"
            removed=1
        fi
    done
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --user unset-environment VK_DRIVER_FILES VK_ICD_FILENAMES \
            NODEVICE_SELECT MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE \
            D500_CF_MODE D500_CF_PACE D500_CF_STATS 2>/dev/null || true
    fi
    [ "$removed" -eq 1 ] || say "no user session wiring found to remove"
    say "the build in $ROOT/build is untouched; delete it by hand if you want"
    say "log out and back in for the change to take effect"
    exit 0
fi

[ "$INSTALL_DEPS" -eq 1 ] && run_install_deps

# --------------------------------------------------------- 1/5 machine checks
head_ "1/5  Checking your machine"
say "system: $DISTRO_NAME (family: $FAMILY)"

missing=()
for bin in cmake python3; do
    command -v "$bin" >/dev/null 2>&1 || missing+=("$bin")
done
CXX_FOUND=""
for cxx in "${CXX:-}" g++ clang++ c++; do
    [ -n "$cxx" ] && command -v "$cxx" >/dev/null 2>&1 && { CXX_FOUND="$cxx"; break; }
done
[ -n "$CXX_FOUND" ] || missing+=("c++-compiler(g++/clang++)")
if [ ${#missing[@]} -ne 0 ]; then
    warn "missing build tools: ${missing[*]}"
    say  "install dependencies for $DISTRO_NAME with:"
    say  "  $(distro_dep_hint)"
    say  "or re-run:  $0 --install-deps"
    die  "cannot continue without build tools"
fi
ok "build tools present (compiler: $CXX_FOUND)"

# Portable shared-library lookup across glibc (/sbin/ldconfig), Debian multiarch,
# Fedora/openSUSE lib64, Alpine musl (no ldconfig -p), and NixOS (/run/opengl-driver).
find_shared_lib() {
    local soname="$1"
    local hit=""
    hit="$(PATH="$PATH:/usr/sbin:/sbin" ldconfig -p 2>/dev/null | awk -v s="$soname" 'index($0, s) {print $NF; exit}' || true)"
    if [ -n "$hit" ] && [ -e "$hit" ]; then
        printf '%s\n' "$hit"; return 0
    fi
    for d in \
        /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib/powerpc64le-linux-gnu /usr/lib/riscv64-linux-gnu \
        /usr/lib64 /run/opengl-driver/lib /run/current-system/sw/lib \
        /usr/local/lib64 /usr/local/lib /usr/lib /lib/x86_64-linux-gnu /lib64 /lib; do
        if [ -e "$d/$soname" ]; then
            printf '%s\n' "$d/$soname"; return 0
        fi
    done
    if python3 - "$soname" <<'PY' >/dev/null 2>&1; then
import ctypes, sys
ctypes.CDLL(sys.argv[1])
PY
        printf '%s\n' "$soname"; return 0
    fi
    return 1
}

if VK_LIB="$(find_shared_lib libvulkan.so.1)"; then
    ok "Vulkan loader present ($VK_LIB)"
else
    warn "Vulkan loader (libvulkan.so.1) not found"
    say  "install dependencies with: $(distro_dep_hint)"
    die  "missing libvulkan.so.1"
fi

RADV64="$(python3 "$ROOT/scripts/detect_radv_icd.py" --bits 64 2>/dev/null || true)"
if [ -n "$RADV64" ]; then
    ok "64-bit Mesa RADV present: $RADV64"
else
    warn "64-bit libvulkan_radeon.so not found - Mesa RADV is required at runtime"
    say  "install with: $(distro_dep_hint)"
fi

RADV32="$(python3 "$ROOT/scripts/detect_radv_icd.py" --bits 32 2>/dev/null || true)"
if [ -n "$RADV32" ]; then
    ok "32-bit Mesa RADV present: $RADV32"
else
    say "note: 32-bit RADV not installed (optional, only needed for 32-bit games: $(distro_32bit_hint))"
fi

if DRM_AMDGPU="$(find_shared_lib libdrm_amdgpu.so.1)"; then
    ok "libdrm_amdgpu present ($DRM_AMDGPU)"
else
    warn "libdrm_amdgpu.so.1 not found - hardware async SDMA needs libdrm ($(distro_dep_hint))"
fi

# Hardware sanity via Linux kernel sysfs first (works even when pciutils/lspci is not installed!)
amd_gpus=0
amd_dev_ids=()
for vfile in /sys/class/drm/card[0-9]*/device/vendor; do
    [ -r "$vfile" ] || continue
    ven="$(tr -d '[:space:]' < "$vfile" 2>/dev/null || true)"
    if [ "$ven" = "0x1002" ]; then
        amd_gpus=$((amd_gpus + 1))
        dfile="$(dirname "$vfile")/device"
        if [ -r "$dfile" ]; then
            did="$(tr -d '[:space:]' < "$dfile" 2>/dev/null || true)"
            already=0
            for existing in "${amd_dev_ids[@]:-}"; do
                [ "$existing" = "$did" ] && already=1
            done
            [ "$already" -eq 0 ] && amd_dev_ids+=("$did")
        fi
    fi
done
if [ "$amd_gpus" -eq 0 ] && command -v lspci >/dev/null 2>&1; then
    amd_gpus="$(lspci -nn 2>/dev/null | grep -Ei 'vga|3d|display' | grep -ciE 'amd|ati' || true)"
fi

if [ "${amd_gpus:-0}" -ge 2 ]; then
    ok "$amd_gpus AMD GPU(s) detected"
    if [ "${#amd_dev_ids[@]}" -gt 1 ]; then
        warn "AMD GPU device IDs differ (${amd_dev_ids[*]}); dual-GPU fusion expects two identical GPUs"
    fi
else
    warn "found ${amd_gpus:-0} AMD GPU(s); dual-GPU fusion requires 2 identical AMD GPUs"
    [ "$FORCE" = 1 ] || die "re-run with --force to build anyway"
fi

render_nodes=(/dev/dri/renderD*)
if [ -e "${render_nodes[0]:-}" ]; then
    unreadable_node=""
    for rn in "${render_nodes[@]}"; do
        if [ ! -r "$rn" ] || [ ! -w "$rn" ]; then
            unreadable_node="$rn"; break
        fi
    done
    if [ -n "$unreadable_node" ]; then
        warn "no read/write permission on $unreadable_node (fix: ${PRIV_CMD:+$PRIV_CMD }usermod -aG render,video \"$USER\" && re-login)"
    fi
fi

# --------------------------------------------------------------- 2/5 building
head_ "2/5  Building"
JOBS="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$ROOT/build" -j"$JOBS" >/dev/null
SO="$ROOT/build/libvulkan_d500_crossfire.so"
[ -f "$SO" ] || die "build did not produce $SO"
SO_BYTES="$(wc -c < "$SO" | tr -d '[:space:]')"
ok "built $(basename "$SO") (${SO_BYTES} bytes)"

if [ -f "$ROOT/build/cf-bench" ]; then
    ok "benchmark built (cf-bench)"
else
    warn "cf-bench not built (optional; needs glslc or glslangValidator + libxcb development headers)"
fi

# -------------------------------------------------------------- 3/5 verifying
head_ "3/5  Verifying"
if [ -x "$ROOT/build/cf-sync-test" ]; then
    out="$("$ROOT/build/cf-sync-test" 2>&1 || true)"
    case "$out" in
        *"0 failed checks"*) ok "unit tests: 0 failed checks" ;;
        *) die "unit tests failed: $out" ;;
    esac
else
    warn "cf-sync-test not built, skipping"
fi

MANIFEST="$ROOT/d500_crossfire_icd.json"
MANIFEST_32="$ROOT/build/radeon_icd_i386.json"
[ -f "$MANIFEST_32" ] || MANIFEST_32="$ROOT/radeon_icd_i386.json"
python3 - "$MANIFEST" <<'PY' || exit 1
import json, os, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))["ICD"]
lib = m["library_path"]
if not os.path.isfile(lib):
    sys.exit(f"manifest points at a missing library: {lib}")
print(f"  \033[32mok\033[0m   manifest -> {lib}")
PY

if [ "$MODE" = check ]; then
    head_ "Build verified; nothing was changed (--check)"
    say "to enable for your user session: $0"
    exit 0
fi

# ---------------------------------------------------- 4/5 universal user setup
head_ "4/5  Enabling for this user"
ICDS="$MANIFEST:$MANIFEST_32"

check_stray_backups() {
    local dir="$1"
    [ -d "$dir" ] || return 0
    local stray
    stray="$(find "$dir" -maxdepth 1 -type f \( -name '*.bak*' -o -name '*~' -o -name '*.orig' -o -name '*.save' \) 2>/dev/null | head -5 || true)"
    if [ -n "$stray" ]; then
        warn "backup files in $dir are ALSO sourced and will override settings:"
        printf '       %s\n' $stray
        warn "move backups outside $dir"
    fi
}

PRIMARY_ENVFILE=""
if [ -d "$HOME/.config/uwsm" ]; then
    ENVDIR="$HOME/.config/uwsm/env.d"
    ENVFILE="$ENVDIR/50-d500-crossfire"
    mkdir -p "$ENVDIR"
    check_stray_backups "$ENVDIR"
    cat > "$ENVFILE" <<EOF
# D500-CrossFire virtual dual-GPU Vulkan ICD - written by scripts/install.sh
# Remove this file (or run scripts/install.sh --uninstall) to revert to stock RADV.
# NOTE: uwsm sources every file in this directory in filename order, so do not
# keep backups here: a stray *.bak would silently override these values.
export VK_DRIVER_FILES="$ICDS"
export VK_ICD_FILENAMES="$ICDS"
export NODEVICE_SELECT=1
export MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
export D500_CF_MODE=afr
export D500_CF_PACE=1
export D500_CF_STATS=0
EOF
    PRIMARY_ENVFILE="$ENVFILE"
    ok "wrote $ENVFILE (uwsm shell syntax)"
else
    # Canonical shell env snippet usable by Plasma, X11 ~/.xsessionrc, and OpenRC/runit ~/.profile
    SNIPPET_DIR="$HOME/.config/d500-crossfire"
    SNIPPET="$SNIPPET_DIR/env.sh"
    mkdir -p "$SNIPPET_DIR"
    cat > "$SNIPPET" <<EOF
# D500-CrossFire virtual dual-GPU Vulkan ICD - written by scripts/install.sh
# Run ./scripts/install.sh --uninstall to remove all session hooks cleanly.
export VK_DRIVER_FILES="$ICDS"
export VK_ICD_FILENAMES="$ICDS"
export NODEVICE_SELECT=1
export MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
export D500_CF_MODE=afr
export D500_CF_PACE=1
export D500_CF_STATS=0
EOF
    PRIMARY_ENVFILE="$SNIPPET"
    ok "wrote $SNIPPET"

    # 1. systemd user environment.d (GNOME, KDE Wayland, Sway, Cosmic, systemd distros)
    if [ -d /run/systemd/system ] || command -v systemctl >/dev/null 2>&1; then
        SD_DIR="$HOME/.config/environment.d"
        SD_FILE="$SD_DIR/50-d500-crossfire.conf"
        mkdir -p "$SD_DIR"
        check_stray_backups "$SD_DIR"
        cat > "$SD_FILE" <<EOF
# D500-CrossFire virtual dual-GPU Vulkan ICD - written by scripts/install.sh
# Run ./scripts/install.sh --uninstall to revert to stock RADV.
VK_DRIVER_FILES=$ICDS
VK_ICD_FILENAMES=$ICDS
NODEVICE_SELECT=1
MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
D500_CF_MODE=afr
D500_CF_PACE=1
D500_CF_STATS=0
EOF
        PRIMARY_ENVFILE="$SD_FILE"
        ok "wrote $SD_FILE (systemd environment.d)"
    fi

    # 2. KDE Plasma workspace hook (covers both Plasma Wayland and Plasma X11 under SDDM)
    if [ -d "$HOME/.config/plasma-workspace" ] || command -v plasmashell >/dev/null 2>&1 || [ "${XDG_CURRENT_DESKTOP:-}" = "KDE" ]; then
        KDE_DIR="$HOME/.config/plasma-workspace/env"
        KDE_FILE="$KDE_DIR/50-d500-crossfire.sh"
        mkdir -p "$KDE_DIR"
        cat > "$KDE_FILE" <<EOF
# D500-CrossFire KDE Plasma session hook - written by scripts/install.sh
[ -r "$SNIPPET" ] && . "$SNIPPET"
EOF
        ok "wrote $KDE_FILE (KDE Plasma env)"
    fi

    # 3. Debian / Ubuntu / Mint X11 sessions (LightDM / Xsession source ~/.xsessionrc)
    if [ -f /etc/debian_version ] && { [ "${XDG_SESSION_TYPE:-}" = "x11" ] || [ -d /etc/X11/Xsession.d ] || [ -f "$HOME/.xsessionrc" ]; }; then
        upsert_marker_block "$HOME/.xsessionrc" "$SNIPPET"
    fi

    # 4. Non-systemd distros (Void runit, Gentoo/Alpine/Artix OpenRC/dinit/s6) or TTY/startx logins
    if [ ! -d /run/systemd/system ]; then
        upsert_marker_block "$HOME/.profile" "$SNIPPET"
    fi
fi

# Apply immediately to active systemd / D-Bus user activation environment where supported
if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then
    systemctl --user set-environment VK_DRIVER_FILES="$ICDS" VK_ICD_FILENAMES="$ICDS" \
        NODEVICE_SELECT=1 MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 \
        D500_CF_MODE=afr D500_CF_PACE=1 D500_CF_STATS=0 2>/dev/null \
        && ok "applied to the current systemd user session" \
        || warn "could not update the live systemd user session (a re-login will apply it)"
fi
if command -v dbus-update-activation-environment >/dev/null 2>&1; then
    VK_DRIVER_FILES="$ICDS" VK_ICD_FILENAMES="$ICDS" \
    NODEVICE_SELECT=1 MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 \
    D500_CF_MODE=afr D500_CF_PACE=1 D500_CF_STATS=0 \
        dbus-update-activation-environment --systemd \
        VK_DRIVER_FILES VK_ICD_FILENAMES NODEVICE_SELECT \
        MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE D500_CF_MODE D500_CF_PACE D500_CF_STATS \
        2>/dev/null || true
fi

head_ "5/5  Done"
say "Log out and back in so every desktop app and launcher picks it up"
say "(an already-running compositor or Steam client keeps its old environment)."
say ""
say "Then verify with:   ./scripts/d500-cf-doctor"
say "No Steam launch options are needed after re-login (D500_CF_MODE=afr and"
say "D500_CF_PACE=1 are enabled by default; use Proton 9.0 for DX8-11 titles)."

if command -v flatpak >/dev/null 2>&1 && flatpak info com.valvesoftware.Steam >/dev/null 2>&1; then
    say ""
    say "Flatpak Steam detected! Grant sandbox read access to this build with:"
    say "  flatpak override --user --filesystem=\"$ROOT:ro\" --env=VK_DRIVER_FILES=\"$ICDS\" --env=NODEVICE_SELECT=1 --env=MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 --env=D500_CF_MODE=afr --env=D500_CF_PACE=1 com.valvesoftware.Steam"
fi

say ""
say "To revert to stock RADV at any time:  ./scripts/install.sh --uninstall"
