#!/usr/bin/env bash
# ==============================================================================
# D500-CrossFire Installer & Setup Utility
# Virtual Multi-GPU Vulkan 1.3 Driver (AFR / SFR / Hardware Async SDMA)
#
# One-liner install (any Linux distro, zero source build needed when prebuilt exists):
#   curl -fsSL https://raw.githubusercontent.com/vindeckyy/d500-crossfire/main/scripts/install.sh | bash
#
# Or from a release archive / git clone:
#   ./scripts/install.sh
# ==============================================================================
set -euo pipefail

DRIVER_VERSION="v2.3.1"
GH_REPO="${D500_CF_REPO:-vindeckyy/d500-crossfire}"
GH_BRANCH="${D500_CF_BRANCH:-main}"

# ------------------------------------------------------ CLI options & defaults
ACTION="install"         # install | uninstall | check | print_deps | enable_only | disable_session
ACQUIRE_MODE="auto"      # auto | prebuilt | source
PORTABLE_BUILD=0
FORCE_GPU=0
AUTO_INSTALL_DEPS=1
FORCE_INSTALL_DEPS=0
ASSUME_YES=0
NON_INTERACTIVE=0
GLOBAL_SESSION=1
IN_PLACE=0
UPDATE_MODE=0
VERBOSE=0
DEFAULT_CF_MODE="${D500_CF_MODE:-afr}"
REQ_VERSION=""
LOCAL_TARBALL=""
CUSTOM_PREFIX=""
CUSTOM_BINDIR=""

show_help() {
    cat <<'EOF'
D500-CrossFire Installer - Virtual Multi-GPU Vulkan 1.3 Driver

Usage:
  install.sh [options]

Installation Modes:
  (default)               Auto-detect distro, install any missing packages, use prebuilt
                          driver (or seamlessly build from source if needed), and enable
  --prebuilt              Use prebuilt binary only (never compile from source)
  --from-source, --build  Compile locally from source (auto-installs build tools if missing)
  --tarball <file.tar.gz> Install from a downloaded local release archive
  --version <vX.Y.Z>      Install a specific release tag instead of latest
  --update                Update an existing installation to the latest release/source
  --in-place              Point session directly at this git checkout instead of ~/.local

Configuration & Scope:
  --mode <afr|sfr|single> Set default rendering mode (default: afr)
  --local-only            Install driver & d500-cf wrappers without global session hooks
  --enable-only           Enable/refresh global session hooks for an existing install
  --disable-session       Remove global session hooks (keep driver & d500-cf-run wrapper)
  --prefix <dir>          Install directory (default: ~/.local/share/d500-crossfire)
  --bin-dir <dir>         CLI symlink directory (default: ~/.local/bin)

Dependencies & Diagnostics:
  -y, --yes               Automatic yes to package installation & permission prompts
  --no-install-deps       Do not invoke system package managers (check & report only)
  --print-deps            Show detected distro & exact package commands, then exit
  --check                 Verify binary/build, ABI linkage, and unit tests without installing
  --uninstall             Cleanly remove session hooks, Flatpak overrides, and user files
  --force                 Proceed even if fewer than 2 identical AMD GPUs are detected
  -v, --verbose           Show full compiler and package-manager output
  -h, --help              Show this help screen

Examples:
  ./scripts/install.sh                      # Zero-hassle automatic install
  ./scripts/install.sh -y                   # Unattended install with auto-dependencies
  ./scripts/install.sh --mode sfr           # Install with Split Frame Rendering as default
  ./scripts/install.sh --from-source        # Force a native local C++20/LTO source build
  ./scripts/install.sh --uninstall          # Revert cleanly to stock Mesa RADV
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --uninstall|uninstall)       ACTION="uninstall"; shift ;;
        --check)                     ACTION="check"; shift ;;
        --print-deps)                ACTION="print_deps"; shift ;;
        --enable-only)               ACTION="enable_only"; shift ;;
        --disable-session)           ACTION="disable_session"; shift ;;
        --prebuilt)                  ACQUIRE_MODE="prebuilt"; shift ;;
        --from-source|--build)       ACQUIRE_MODE="source"; shift ;;
        --portable)                  PORTABLE_BUILD=1; shift ;;
        --update)                    UPDATE_MODE=1; shift ;;
        --in-place)                  IN_PLACE=1; shift ;;
        --local-only|--no-global)    GLOBAL_SESSION=0; shift ;;
        --install-deps)              AUTO_INSTALL_DEPS=1; FORCE_INSTALL_DEPS=1; shift ;;
        --no-install-deps)           AUTO_INSTALL_DEPS=0; shift ;;
        -y|--yes)                    ASSUME_YES=1; shift ;;
        --non-interactive)           NON_INTERACTIVE=1; shift ;;
        --force)                     FORCE_GPU=1; shift ;;
        -v|--verbose)                VERBOSE=1; shift ;;
        --mode)
            [ $# -ge 2 ] || { echo "error: --mode requires afr, sfr, or single" >&2; exit 2; }
            DEFAULT_CF_MODE="${2,,}"; shift 2 ;;
        --mode=*)
            DEFAULT_CF_MODE="${1#*=}"; DEFAULT_CF_MODE="${DEFAULT_CF_MODE,,}"; shift ;;
        --version)
            [ $# -ge 2 ] || { echo "error: --version requires a tag (e.g. v2.3.1)" >&2; exit 2; }
            REQ_VERSION="$2"; shift 2 ;;
        --version=*)
            REQ_VERSION="${1#*=}"; shift ;;
        --tarball)
            [ $# -ge 2 ] || { echo "error: --tarball requires a file path" >&2; exit 2; }
            LOCAL_TARBALL="$2"; shift 2 ;;
        --tarball=*)
            LOCAL_TARBALL="${1#*=}"; shift ;;
        --repo)
            [ $# -ge 2 ] || { echo "error: --repo requires owner/name" >&2; exit 2; }
            GH_REPO="$2"; shift 2 ;;
        --prefix)
            [ $# -ge 2 ] || { echo "error: --prefix requires a directory path" >&2; exit 2; }
            CUSTOM_PREFIX="$2"; shift 2 ;;
        --prefix=*)
            CUSTOM_PREFIX="${1#*=}"; shift ;;
        --bin-dir)
            [ $# -ge 2 ] || { echo "error: --bin-dir requires a directory path" >&2; exit 2; }
            CUSTOM_BINDIR="$2"; shift 2 ;;
        --bin-dir=*)
            CUSTOM_BINDIR="${1#*=}"; shift ;;
        -h|--help)
            show_help; exit 0 ;;
        *)
            echo "Unknown option: $1 (run with --help for usage)" >&2
            exit 2 ;;
    esac
done

case "$DEFAULT_CF_MODE" in
    afr|sfr|single) ;;
    *) echo "Invalid --mode '$DEFAULT_CF_MODE' (expected: afr, sfr, or single)" >&2; exit 2 ;;
esac

if [ -n "$REQ_VERSION" ]; then
    case "$REQ_VERSION" in
        v*) ;;
        *)  REQ_VERSION="v$REQ_VERSION" ;;
    esac
fi

# ------------------------------------------------ terminal UI & logging helpers
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ] && [ "${TERM:-}" != "dumb" ]; then
    C_RESET=$'\033[0m'
    C_BOLD=$'\033[1m'
    C_DIM=$'\033[2m'
    C_GREEN=$'\033[32m'
    C_YELLOW=$'\033[33m'
    C_RED=$'\033[31m'
    C_CYAN=$'\033[36m'
    C_BLUE=$'\033[34m'
else
    C_RESET=""; C_BOLD=""; C_DIM=""; C_GREEN=""; C_YELLOW=""; C_RED=""; C_CYAN=""; C_BLUE=""
fi

LOCALE_STR="${LC_ALL:-${LC_CTYPE:-${LANG:-}}}"
case "$LOCALE_STR" in
    *UTF-8*|*utf-8*|*utf8*)
        SYM_OK="✓"; SYM_WARN="!"; SYM_ERR="✗"; SYM_INFO="•"; SYM_ARR="→" ;;
    *)
        SYM_OK="[ok]"; SYM_WARN="[!!]"; SYM_ERR="[xx]"; SYM_INFO="*"; SYM_ARR="->" ;;
esac

say()   { printf '    %s\n' "$*"; }
info()  { printf '  %s%s%s %s\n' "$C_BLUE" "$SYM_INFO" "$C_RESET" "$*"; }
ok()    { printf '  %s%s%s %s\n' "$C_GREEN$C_BOLD" "$SYM_OK" "$C_RESET" "$*"; }
warn()  { printf '  %s%s%s %s%s%s\n' "$C_YELLOW$C_BOLD" "$SYM_WARN" "$C_RESET" "$C_YELLOW" "$*" "$C_RESET"; }
die()   { printf '\n  %s%s Error:%s %s\n' "$C_RED$C_BOLD" "$SYM_ERR" "$C_RESET" "$*" >&2; exit 1; }
step_header() {
    printf '\n%s[%s]%s %s%s%s\n' "$C_CYAN$C_BOLD" "$1" "$C_RESET" "$C_BOLD" "$2" "$C_RESET"
}

can_prompt() {
    [ "$ASSUME_YES" -eq 0 ] && [ "$NON_INTERACTIVE" -eq 0 ] && [ -t 1 ] && [ -r /dev/tty ]
}

confirm_prompt() {
    local prompt="$1" default_ans="${2:-Y}" reply=""
    if [ "$ASSUME_YES" -eq 1 ]; then
        return 0
    fi
    if ! can_prompt; then
        [ "$default_ans" = "Y" ] && return 0 || return 1
    fi
    local hint="[Y/n]"
    [ "$default_ans" = "N" ] && hint="[y/N]"
    printf '  %s?%s %s %s%s%s ' "$C_CYAN$C_BOLD" "$C_RESET" "$prompt" "$C_DIM" "$hint" "$C_RESET" > /dev/tty
    IFS= read -r reply < /dev/tty || reply=""
    reply="${reply:-$default_ans}"
    case "${reply,,}" in
        y|yes) return 0 ;;
        *)     return 1 ;;
    esac
}

WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/d500-cf-install.XXXXXX")"
cleanup_tmp() {
    rm -rf "$WORK_TMP" 2>/dev/null || true
}
trap cleanup_tmp EXIT

run_logged() {
    local label="$1"; shift
    local logfile="$WORK_TMP/cmd.log"
    : > "$logfile"
    if [ "$VERBOSE" -eq 1 ]; then
        info "$label"
        "$@"
        return $?
    fi
    if [ -t 1 ]; then
        printf '  %s…%s %s' "$C_CYAN" "$C_RESET" "$label"
    fi
    if "$@" >"$logfile" 2>&1; then
        if [ -t 1 ]; then
            printf '\r\033[2K'
        fi
        ok "$label"
        return 0
    else
        local rc=$?
        if [ -t 1 ]; then
            printf '\r\033[2K'
        fi
        printf '  %s%s%s %s (exit %d)\n' "$C_RED$C_BOLD" "$SYM_ERR" "$C_RESET" "$label" "$rc" >&2
        if [ -s "$logfile" ]; then
            printf '%s--- command output (last 35 lines) ---%s\n' "$C_DIM" "$C_RESET" >&2
            tail -n 35 "$logfile" >&2 || true
            printf '%s--------------------------------------%s\n' "$C_DIM" "$C_RESET" >&2
        fi
        return "$rc"
    fi
}

# -------------------------------------- target user & execution context safety
# If invoked via 'sudo ./install.sh', install system packages as root while keeping
# all user config/driver files in the real desktop user's $HOME with proper ownership.
RUNNING_AS_ROOT=0
[ "$(id -u)" -eq 0 ] && RUNNING_AS_ROOT=1

TARGET_USER="${USER:-$(id -un 2>/dev/null || echo root)}"
TARGET_HOME="${HOME:-/root}"
if [ "$RUNNING_AS_ROOT" -eq 1 ]; then
    REAL_INVOKER="${SUDO_USER:-${DOAS_USER:-}}"
    if [ -n "$REAL_INVOKER" ] && [ "$REAL_INVOKER" != "root" ]; then
        TARGET_USER="$REAL_INVOKER"
        invoker_home=""
        if command -v getent >/dev/null 2>&1; then
            invoker_home="$(getent passwd "$TARGET_USER" 2>/dev/null | cut -d: -f6 || true)"
        fi
        if [ -z "$invoker_home" ] && [ -r /etc/passwd ]; then
            invoker_home="$(awk -F: -v u="$TARGET_USER" '$1 == u {print $6; exit}' /etc/passwd)"
        fi
        [ -n "$invoker_home" ] && TARGET_HOME="$invoker_home"
    fi
fi
TARGET_UID="$(id -u "$TARGET_USER" 2>/dev/null || id -u)"
TARGET_GID="$(id -g "$TARGET_USER" 2>/dev/null || id -g)"

fix_target_ownership() {
    local path="$1"
    if [ "$RUNNING_AS_ROOT" -eq 1 ] && [ "$TARGET_UID" -ne 0 ] && [ -e "$path" ]; then
        chown -R "$TARGET_UID:$TARGET_GID" "$path" 2>/dev/null || true
    fi
}

run_as_target_user() {
    if [ "$RUNNING_AS_ROOT" -eq 1 ] && [ "$TARGET_UID" -ne 0 ]; then
        if command -v sudo >/dev/null 2>&1; then
            sudo -u "$TARGET_USER" -H "$@"
        elif command -v runuser >/dev/null 2>&1; then
            runuser -u "$TARGET_USER" -- "$@"
        else
            "$@"
        fi
    else
        "$@"
    fi
}

# Detect script origin: git/source checkout, prebuilt release bundle, installed prefix, or piped standalone
CONTEXT="standalone"
SCRIPT_DIR=""
REPO_ROOT=""
BUNDLE_ROOT=""

RAW_SELF="${BASH_SOURCE[0]:-}"
if [ -n "$RAW_SELF" ] && [ -f "$RAW_SELF" ]; then
    if command -v readlink >/dev/null 2>&1; then
        RESOLVED_SELF="$(readlink -f "$RAW_SELF" 2>/dev/null || printf '%s' "$RAW_SELF")"
    else
        RESOLVED_SELF="$RAW_SELF"
    fi
    SCRIPT_DIR="$(cd "$(dirname "$RESOLVED_SELF")" && pwd)"
    PARENT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
    if [ -f "$PARENT_DIR/CMakeLists.txt" ] && [ -f "$PARENT_DIR/src/icd_entry.cpp" ]; then
        CONTEXT="repo"
        REPO_ROOT="$PARENT_DIR"
    elif [ -f "$PARENT_DIR/lib/libvulkan_d500_crossfire.so" ]; then
        CONTEXT="bundle"
        BUNDLE_ROOT="$PARENT_DIR"
    elif [ -f "$SCRIPT_DIR/lib/libvulkan_d500_crossfire.so" ]; then
        CONTEXT="bundle"
        BUNDLE_ROOT="$SCRIPT_DIR"
    fi
fi

resolve_xdg_data_dir() {
    if [ -n "${XDG_DATA_HOME:-}" ]; then
        case "$XDG_DATA_HOME" in
            "$TARGET_HOME"/*) printf '%s\n' "$XDG_DATA_HOME"; return 0 ;;
        esac
    fi
    printf '%s/.local/share\n' "$TARGET_HOME"
}

if [ "$IN_PLACE" -eq 1 ]; then
    [ "$CONTEXT" = "repo" ] || die "--in-place can only be used from inside a git/source checkout"
    INSTALL_PREFIX="$REPO_ROOT"
else
    INSTALL_PREFIX="${CUSTOM_PREFIX:-$(resolve_xdg_data_dir)/d500-crossfire}"
fi
BIN_DIR="${CUSTOM_BINDIR:-$TARGET_HOME/.local/bin}"

# Detect architecture & libc flavor (glibc vs musl)
RAW_ARCH="$(uname -m 2>/dev/null || echo unknown)"
case "$RAW_ARCH" in
    x86_64|amd64)   ARCH="x86_64" ;;
    aarch64|arm64)  ARCH="aarch64" ;;
    *)              ARCH="$RAW_ARCH" ;;
esac

detect_libc_flavor() {
    if [ -e /lib/ld-musl-x86_64.so.1 ] || [ -e /lib/ld-musl-aarch64.so.1 ]; then
        if [ ! -e /lib64/ld-linux-x86-64.so.2 ] && [ ! -e /usr/lib64/ld-linux-x86-64.so.2 ] && [ ! -e /lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 ]; then
            echo "musl"; return
        fi
    fi
    if command -v ldd >/dev/null 2>&1; then
        local ver
        ver="$(ldd --version 2>&1 | head -1 || true)"
        case "${ver,,}" in
            *musl*) echo "musl"; return ;;
        esac
    fi
    echo "glibc"
}
LIBC_FLAVOR="$(detect_libc_flavor)"

# -------------------------------------- privilege & distro package auto-detect
PRIV_CMD=""
if [ "$RUNNING_AS_ROOT" -eq 1 ]; then
    PRIV_CMD=""
elif command -v sudo >/dev/null 2>&1; then
    PRIV_CMD="sudo"
elif command -v doas >/dev/null 2>&1; then
    PRIV_CMD="doas"
elif command -v pkexec >/dev/null 2>&1; then
    PRIV_CMD="pkexec"
elif command -v su >/dev/null 2>&1; then
    PRIV_CMD="su"
fi

run_privileged() {
    if [ "$RUNNING_AS_ROOT" -eq 1 ]; then
        "$@"
    elif [ "$PRIV_CMD" = "su" ]; then
        local quoted="" arg
        for arg in "$@"; do
            quoted="$quoted '$(printf '%s' "$arg" | sed "s/'/'\\\\''/g")'"
        done
        su -c "$quoted"
    elif [ -n "$PRIV_CMD" ]; then
        "$PRIV_CMD" "$@"
    else
        die "root privileges are required to run '$*', and sudo/doas/su was not found"
    fi
}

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

detect_distro_family() {
    local tags=" ${DISTRO_ID,,} ${DISTRO_LIKE,,} "
    if [ "${DISTRO_ID,,}" = "nixos" ] || [ -e /etc/NIXOS ] || command -v nixos-version >/dev/null 2>&1; then
        echo "nixos"; return
    fi
    if [ "${DISTRO_ID,,}" = "steamos" ] && command -v steamos-readonly >/dev/null 2>&1; then
        echo "immutable-steamos"; return
    fi
    if [ -e /run/ostree-booted ] && command -v rpm-ostree >/dev/null 2>&1; then
        echo "immutable-ostree"; return
    fi
    case "$tags" in
        *" arch "*|*" cachyos "*|*" endeavouros "*|*" manjaro "*|*" garuda "*|*" artix "*|*" omarchy "*|*" arcolinux "*)
            echo "arch"; return ;;
        *" debian "*|*" ubuntu "*|*" linuxmint "*|*" pop "*|*" zorin "*|*" elementary "*|*" kali "*|*" neon "*|*" tuxedo "*)
            echo "debian"; return ;;
        *" fedora "*|*" rhel "*|*" centos "*|*" almalinux "*|*" rocky "*|*" nobara "*|*" ultramarine "*|*" ol "*)
            echo "fedora"; return ;;
        *" opensuse "*|*" suse "*|*" sles "*)
            echo "suse"; return ;;
        *" void "*)
            echo "void"; return ;;
        *" gentoo "*|*" calculate "*)
            echo "gentoo"; return ;;
        *" alpine "*|*" chimera "*)
            echo "alpine"; return ;;
        *" solus "*)
            echo "solus"; return ;;
    esac
    if command -v pacman >/dev/null 2>&1; then echo "arch"
    elif command -v apt-get >/dev/null 2>&1; then echo "debian"
    elif command -v dnf >/dev/null 2>&1 || command -v dnf5 >/dev/null 2>&1; then echo "fedora"
    elif command -v zypper >/dev/null 2>&1; then echo "suse"
    elif command -v xbps-install >/dev/null 2>&1; then echo "void"
    elif command -v emerge >/dev/null 2>&1; then echo "gentoo"
    elif command -v apk >/dev/null 2>&1; then echo "alpine"
    elif command -v eopkg >/dev/null 2>&1; then echo "solus"
    else echo "generic"
    fi
}

FAMILY="$(detect_distro_family)"
DNF_BIN="dnf"
command -v dnf >/dev/null 2>&1 || { command -v dnf5 >/dev/null 2>&1 && DNF_BIN="dnf5"; }

distro_runtime_dep_hint() {
    local p="${PRIV_CMD:+$PRIV_CMD }"
    [ "$PRIV_CMD" = "su" ] && p="su -c "
    case "$FAMILY" in
        arch)   echo "${p}pacman -S --needed libdrm vulkan-icd-loader vulkan-radeon vulkan-tools" ;;
        debian) echo "${p}apt-get update && ${p}apt-get install -y libdrm2 libdrm-amdgpu1 libvulkan1 mesa-vulkan-drivers vulkan-tools" ;;
        fedora) echo "${p}${DNF_BIN} install -y libdrm vulkan-loader mesa-vulkan-drivers vulkan-tools" ;;
        suse)   echo "${p}zypper install -y libdrm2 libdrm_amdgpu1 libvulkan1 libvulkan_radeon vulkan-tools" ;;
        void)   echo "${p}xbps-install -Sy libdrm vulkan-loader mesa-vulkan-radeon Vulkan-Tools" ;;
        gentoo) echo "${p}emerge --noreplace x11-libs/libdrm media-libs/vulkan-loader media-libs/mesa dev-util/vulkan-tools" ;;
        alpine) echo "${p}apk add libdrm vulkan-loader mesa-vulkan-ati vulkan-tools" ;;
        solus)  echo "${p}eopkg install -y libdrm vulkan mesalib vulkan-tools" ;;
        immutable-ostree|immutable-steamos)
            echo "Built-in on $DISTRO_NAME (Mesa RADV, libvulkan, and libdrm_amdgpu ship in the base image; prebuilt install needs no root)" ;;
        nixos)  echo "Set hardware.graphics.enable = true; in /etc/nixos/configuration.nix" ;;
        *)      echo "Install 64-bit Mesa RADV (libvulkan_radeon.so), Vulkan loader (libvulkan.so.1), and libdrm_amdgpu" ;;
    esac
}

distro_build_dep_hint() {
    local p="${PRIV_CMD:+$PRIV_CMD }"
    [ "$PRIV_CMD" = "su" ] && p="su -c "
    case "$FAMILY" in
        arch)   echo "${p}pacman -S --needed base-devel cmake python pkgconf git curl ca-certificates tar libdrm vulkan-icd-loader vulkan-headers vulkan-radeon shaderc libxcb libx11 wayland vulkan-tools" ;;
        debian) echo "${p}apt-get update && ${p}apt-get install -y build-essential cmake pkg-config python3 git curl ca-certificates tar libdrm-dev libvulkan1 libvulkan-dev mesa-vulkan-drivers glslang-tools libxcb1-dev libx11-dev libwayland-dev vulkan-tools" ;;
        fedora) echo "${p}${DNF_BIN} install -y gcc-c++ make cmake pkgconf-pkg-config python3 git curl ca-certificates tar libdrm-devel vulkan-loader vulkan-loader-devel vulkan-headers mesa-vulkan-drivers glslang libxcb-devel libX11-devel wayland-devel vulkan-tools" ;;
        suse)   echo "${p}zypper install -y gcc-c++ make cmake pkg-config python3 git curl ca-certificates tar libdrm-devel libvulkan1 vulkan-devel libvulkan_radeon glslang-devel libxcb-devel libX11-devel wayland-devel vulkan-tools" ;;
        void)   echo "${p}xbps-install -Sy base-devel cmake pkg-config python3 git curl ca-certificates tar libdrm-devel vulkan-loader vulkan-headers mesa-vulkan-radeon glslang libxcb-devel libX11-devel wayland-devel Vulkan-Tools" ;;
        gentoo) echo "${p}emerge --noreplace dev-build/cmake dev-util/pkgconf dev-lang/python dev-vcs/git x11-libs/libdrm media-libs/vulkan-loader dev-util/vulkan-headers media-libs/mesa dev-util/glslang x11-libs/libxcb x11-libs/libX11 dev-libs/wayland dev-util/vulkan-tools" ;;
        alpine) echo "${p}apk add build-base linux-headers cmake pkgconf python3 git curl ca-certificates tar libdrm-dev vulkan-loader-dev vulkan-headers mesa-vulkan-ati glslang libxcb-dev libx11-dev wayland-dev vulkan-tools" ;;
        solus)  echo "${p}eopkg install -c system.devel && ${p}eopkg install -y cmake pkg-config python3 git curl libdrm-devel vulkan vulkan-devel vulkan-headers mesalib glslang libxcb-devel libx11-devel wayland-devel vulkan-tools" ;;
        immutable-ostree|immutable-steamos)
            echo "No build needed with prebuilt mode (./scripts/install.sh). To compile from source, use distrobox: distrobox create -n cf-build --image fedora:latest && distrobox enter cf-build -- ./scripts/install.sh --from-source --check" ;;
        nixos)  echo "nix-shell -p cmake pkg-config python3 git shaderc vulkan-tools libdrm vulkan-headers vulkan-loader xorg.libxcb xorg.libX11 wayland --run './scripts/install.sh --from-source'" ;;
        *)      echo "Install C++20 compiler (g++/clang++), cmake (>=3.16), python3, pkg-config, git, libdrm-dev, libx11-dev, libxcb-dev, libwayland-dev, Vulkan loader/headers, and Mesa RADV" ;;
    esac
}

distro_32bit_hint() {
    local p="${PRIV_CMD:+$PRIV_CMD }"
    [ "$PRIV_CMD" = "su" ] && p="su -c "
    case "$FAMILY" in
        arch)   echo "${p}pacman -S --needed lib32-vulkan-icd-loader lib32-vulkan-radeon  (with [multilib] enabled in /etc/pacman.conf)" ;;
        debian) echo "${p}dpkg --add-architecture i386 && ${p}apt-get update && ${p}apt-get install -y libvulkan1:i386 mesa-vulkan-drivers:i386" ;;
        fedora) echo "${p}${DNF_BIN} install -y vulkan-loader.i686 mesa-vulkan-drivers.i686" ;;
        suse)   echo "${p}zypper install -y libvulkan1-32bit libvulkan_radeon-32bit" ;;
        void)   echo "${p}xbps-install -Sy void-repo-multilib && ${p}xbps-install -Sy vulkan-loader-32bit mesa-vulkan-radeon-32bit" ;;
        gentoo) echo "Enable ABI_X86=\"64 32\" (abi_x86_32) on media-libs/mesa and media-libs/vulkan-loader" ;;
        nixos)  echo "Set hardware.graphics.enable32Bit = true; in /etc/nixos/configuration.nix" ;;
        *)      echo "Install your distro's 32-bit Mesa RADV package if you run 32-bit Steam/Wine games" ;;
    esac
}

if [ "$ACTION" = "print_deps" ]; then
    printf 'Detected system: %s (family: %s, arch: %s, libc: %s)\n\n' "$DISTRO_NAME" "$FAMILY" "$ARCH" "$LIBC_FLAVOR"
    printf 'Runtime-only packages (for prebuilt binary install — no compiler needed):\n  %s\n\n' "$(distro_runtime_dep_hint)"
    printf 'Full source-build packages (only needed with --from-source):\n  %s\n\n' "$(distro_build_dep_hint)"
    printf 'Optional 32-bit RADV fallback (for 32-bit Steam/Proton/Wine games):\n  %s\n' "$(distro_32bit_hint)"
    exit 0
fi

# ------------------------------- pure-POSIX ELF & shared library auto-discovery
# Zero Python dependency: reads the 5-byte ELF header via POSIX 'od'.
elf_bits_sh() {
    local p="$1"
    [ -e "$p" ] || return 1
    if command -v readlink >/dev/null 2>&1; then
        local rp
        rp="$(readlink -f "$p" 2>/dev/null || true)"
        [ -n "$rp" ] && p="$rp"
    fi
    [ -f "$p" ] || return 1
    local hdr
    hdr="$(od -An -tx1 -N5 "$p" 2>/dev/null | tr -d ' \t\n')"
    case "$hdr" in
        7f454c4602*) printf '64\n'; return 0 ;;
        7f454c4601*) printf '32\n'; return 0 ;;
    esac
    return 1
}

find_shared_lib() {
    local soname="$1" want_bits="${2:-64}" cand=""
    if command -v ldconfig >/dev/null 2>&1 || [ -x /sbin/ldconfig ] || [ -x /usr/sbin/ldconfig ]; then
        while IFS= read -r cand; do
            [ -n "$cand" ] && [ -e "$cand" ] || continue
            if [ "$(elf_bits_sh "$cand" 2>/dev/null || echo 0)" = "$want_bits" ]; then
                printf '%s\n' "$cand"; return 0
            fi
        done < <(PATH="$PATH:/usr/sbin:/sbin" ldconfig -p 2>/dev/null | awk -v s="$soname" 'index($0, s) && /=>/ {print $NF}')
    fi
    local search_dirs=()
    if [ "$want_bits" = "64" ]; then
        search_dirs=(
            /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu
            /usr/lib/aarch64-linux-gnu /lib/aarch64-linux-gnu
            /usr/lib/powerpc64le-linux-gnu /usr/lib/riscv64-linux-gnu
            /usr/lib64 /lib64 /run/opengl-driver/lib /run/current-system/sw/lib
            /usr/local/lib64 /usr/local/lib /usr/lib /lib
        )
    else
        search_dirs=(
            /usr/lib32 /lib32
            /usr/lib/i386-linux-gnu /lib/i386-linux-gnu
            /usr/lib/i686-linux-gnu /lib/i686-linux-gnu
            /run/opengl-driver-32/lib /usr/local/lib32 /usr/lib /lib
        )
    fi
    local d
    for d in "${search_dirs[@]}"; do
        if [ -e "$d/$soname" ] && [ "$(elf_bits_sh "$d/$soname" 2>/dev/null || echo 0)" = "$want_bits" ]; then
            printf '%s\n' "$d/$soname"; return 0
        fi
    done
    return 1
}

find_radv_lib() {
    local bits="${1:-64}" cand=""
    if [ "$bits" = "64" ] && [ -n "${D500_CF_RADV_PATH:-}" ]; then
        if [ "$(elf_bits_sh "$D500_CF_RADV_PATH" 2>/dev/null || echo 0)" = "64" ]; then
            printf '%s\n' "$D500_CF_RADV_PATH"; return 0
        fi
    fi

    # 1. Inspect installed system Vulkan ICD manifests
    local icd_dir mf
    for icd_dir in \
        /run/opengl-driver/share/vulkan/icd.d \
        /run/opengl-driver-32/share/vulkan/icd.d \
        /etc/vulkan/icd.d \
        /usr/local/share/vulkan/icd.d \
        /usr/share/vulkan/icd.d; do
        [ -d "$icd_dir" ] || continue
        for mf in "$icd_dir"/*radeon*.json; do
            [ -f "$mf" ] || continue
            cand="$(sed -n 's/.*"library_path"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$mf" | head -1)"
            case "$cand" in
                /*)
                    if [ "$(elf_bits_sh "$cand" 2>/dev/null || echo 0)" = "$bits" ]; then
                        printf '%s\n' "$cand"; return 0
                    fi
                    ;;
            esac
        done
    done

    # 2. Check ldconfig + filesystem locations matching exact ELF class
    if cand="$(find_shared_lib libvulkan_radeon.so "$bits")"; then
        printf '%s\n' "$cand"; return 0
    fi
    for cand in \
        /usr/lib/x86_64-linux-gnu/GL/default/lib/libvulkan_radeon.so \
        /usr/lib/i386-linux-gnu/GL/default/lib/libvulkan_radeon.so; do
        if [ -e "$cand" ] && [ "$(elf_bits_sh "$cand" 2>/dev/null || echo 0)" = "$bits" ]; then
            printf '%s\n' "$cand"; return 0
        fi
    done
    return 1
}

write_icd_manifests() {
    local so_path="$1" out_64="$2" out_32="$3"
    mkdir -p "$(dirname "$out_64")" "$(dirname "$out_32")"
    cat > "$out_64" <<EOF
{
    "file_format_version": "1.0.1",
    "ICD": {
        "library_path": "$so_path",
        "api_version": "1.3.363"
    }
}
EOF
    local radv32="" api32="1.3.363" icd_dir mf cand_lib cand_api
    radv32="$(find_radv_lib 32 2>/dev/null || true)"
    for icd_dir in /run/opengl-driver-32/share/vulkan/icd.d /etc/vulkan/icd.d /usr/share/vulkan/icd.d; do
        [ -d "$icd_dir" ] || continue
        for mf in "$icd_dir"/*radeon*.json; do
            [ -f "$mf" ] || continue
            cand_lib="$(sed -n 's/.*"library_path"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$mf" | head -1)"
            if [ -n "$cand_lib" ] && [ "$(elf_bits_sh "$cand_lib" 2>/dev/null || echo 0)" = "32" ]; then
                cand_api="$(sed -n 's/.*"api_version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$mf" | head -1)"
                [ -n "$cand_api" ] && api32="$cand_api"
                break 2
            fi
        done
    done
    if [ -z "$radv32" ]; then
        if [ -d /usr/lib/i386-linux-gnu ] || [ -d /usr/lib/x86_64-linux-gnu ]; then
            radv32="/usr/lib/i386-linux-gnu/libvulkan_radeon.so"
        elif [ -d /run/opengl-driver-32/lib ]; then
            radv32="/run/opengl-driver-32/lib/libvulkan_radeon.so"
        elif [ -d /usr/lib64 ] && [ ! -d /usr/lib32 ]; then
            radv32="/usr/lib/libvulkan_radeon.so"
        else
            radv32="/usr/lib32/libvulkan_radeon.so"
        fi
    fi
    cat > "$out_32" <<EOF
{
    "file_format_version": "1.0.1",
    "ICD": {
        "library_path": "$radv32",
        "api_version": "$api32"
    }
}
EOF
}

# ----------------------------------- automatic dependency detection & installer
steam_or_wine_present() {
    command -v steam >/dev/null 2>&1 && return 0
    command -v wine >/dev/null 2>&1 && return 0
    [ -d "$TARGET_HOME/.steam" ] && return 0
    [ -d "$TARGET_HOME/.local/share/Steam" ] && return 0
    return 1
}

install_distro_packages() {
    local profile="$1" # bootstrap | runtime | build
    if [ "$AUTO_INSTALL_DEPS" -eq 0 ]; then
        warn "automatic package installation is disabled (--no-install-deps)"
        if [ "$profile" = "build" ]; then
            say "Run manually: $(distro_build_dep_hint)"
        else
            say "Run manually: $(distro_runtime_dep_hint)"
        fi
        return 1
    fi

    case "$FAMILY" in
        immutable-ostree|immutable-steamos|nixos|generic)
            return 1
            ;;
    esac

    local desc="runtime Vulkan & Mesa RADV packages"
    [ "$profile" = "bootstrap" ] && desc="download & archive utilities (curl, tar, ca-certificates)"
    [ "$profile" = "build" ] && desc="build & runtime packages (C++20 compiler, CMake, libdrm, Mesa RADV, Vulkan)"

    info "Detected missing $desc on $DISTRO_NAME ($FAMILY)."
    if ! confirm_prompt "Automatically download and install required packages for $DISTRO_NAME?" "Y"; then
        warn "skipped package installation"
        return 1
    fi

    local want_32=0
    steam_or_wine_present && [ -z "$(find_radv_lib 32 2>/dev/null || true)" ] && want_32=1

    case "$FAMILY" in
        arch)
            case "$profile" in
                bootstrap)
                    run_privileged pacman -Sy --needed --noconfirm curl ca-certificates tar gzip ;;
                runtime)
                    run_privileged pacman -S --needed --noconfirm libdrm vulkan-icd-loader vulkan-radeon vulkan-tools ;;
                build)
                    run_privileged pacman -S --needed --noconfirm base-devel cmake python pkgconf git curl ca-certificates tar gzip libdrm vulkan-icd-loader vulkan-headers vulkan-radeon shaderc libxcb libx11 wayland vulkan-tools ;;
            esac
            if grep -Eq '^[[:space:]]*\[multilib\]' /etc/pacman.conf 2>/dev/null; then
                if [ "$want_32" -eq 1 ] || [ "$FORCE_INSTALL_DEPS" -eq 1 ]; then
                    run_privileged pacman -S --needed --noconfirm lib32-vulkan-icd-loader lib32-vulkan-radeon || warn "optional 32-bit RADV package skipped"
                fi
            fi
            ;;
        debian)
            if [ "$want_32" -eq 1 ] && [ "$ARCH" = "x86_64" ]; then
                if ! dpkg --print-foreign-architectures 2>/dev/null | grep -qx 'i386'; then
                    run_privileged dpkg --add-architecture i386 || true
                fi
            fi
            run_privileged apt-get update
            case "$profile" in
                bootstrap)
                    run_privileged env DEBIAN_FRONTEND=noninteractive apt-get install -y curl ca-certificates tar gzip ;;
                runtime)
                    run_privileged env DEBIAN_FRONTEND=noninteractive apt-get install -y curl ca-certificates tar gzip libdrm2 libdrm-amdgpu1 libvulkan1 mesa-vulkan-drivers vulkan-tools ;;
                build)
                    run_privileged env DEBIAN_FRONTEND=noninteractive apt-get install -y build-essential cmake pkg-config python3 git curl ca-certificates tar gzip libdrm-dev libvulkan1 libvulkan-dev mesa-vulkan-drivers glslang-tools libxcb1-dev libx11-dev libwayland-dev vulkan-tools \
                    || run_privileged env DEBIAN_FRONTEND=noninteractive apt-get install -y build-essential cmake pkg-config python3 git curl ca-certificates tar gzip libdrm-dev libvulkan1 libvulkan-dev libxcb1-dev libx11-dev libwayland-dev mesa-vulkan-drivers ;;
            esac
            if dpkg --print-foreign-architectures 2>/dev/null | grep -qx 'i386'; then
                if [ "$want_32" -eq 1 ] || [ "$FORCE_INSTALL_DEPS" -eq 1 ]; then
                    run_privileged env DEBIAN_FRONTEND=noninteractive apt-get install -y libvulkan1:i386 mesa-vulkan-drivers:i386 || warn "optional 32-bit RADV package skipped"
                fi
            fi
            ;;
        fedora)
            case "$profile" in
                bootstrap)
                    run_privileged "$DNF_BIN" install -y curl ca-certificates tar gzip ;;
                runtime)
                    run_privileged "$DNF_BIN" install -y curl ca-certificates tar gzip libdrm vulkan-loader mesa-vulkan-drivers vulkan-tools ;;
                build)
                    run_privileged "$DNF_BIN" install -y gcc-c++ make cmake pkgconf-pkg-config python3 git curl ca-certificates tar gzip libdrm-devel vulkan-loader vulkan-loader-devel vulkan-headers mesa-vulkan-drivers glslang libxcb-devel libX11-devel wayland-devel vulkan-tools \
                    || run_privileged "$DNF_BIN" install -y gcc-c++ make cmake pkgconf-pkg-config python3 git curl ca-certificates tar gzip libdrm-devel vulkan-loader vulkan-loader-devel libxcb-devel libX11-devel wayland-devel mesa-vulkan-drivers ;;
            esac
            if [ "$ARCH" = "x86_64" ] && { [ "$want_32" -eq 1 ] || [ "$FORCE_INSTALL_DEPS" -eq 1 ]; }; then
                run_privileged "$DNF_BIN" install -y vulkan-loader.i686 mesa-vulkan-drivers.i686 || warn "optional 32-bit RADV package skipped"
            fi
            ;;
        suse)
            case "$profile" in
                bootstrap)
                    run_privileged zypper --non-interactive install curl ca-certificates tar gzip ;;
                runtime)
                    run_privileged zypper --non-interactive install curl ca-certificates tar gzip libdrm2 libdrm_amdgpu1 libvulkan1 libvulkan_radeon vulkan-tools ;;
                build)
                    run_privileged zypper --non-interactive install gcc-c++ make cmake pkg-config python3 git curl ca-certificates tar gzip libdrm-devel libvulkan1 vulkan-devel libvulkan_radeon glslang-devel libxcb-devel libX11-devel wayland-devel vulkan-tools \
                    || run_privileged zypper --non-interactive install gcc-c++ make cmake pkg-config python3 git curl ca-certificates tar gzip libdrm-devel libvulkan1 vulkan-devel libxcb-devel libX11-devel wayland-devel libvulkan_radeon ;;
            esac
            if [ "$ARCH" = "x86_64" ] && { [ "$want_32" -eq 1 ] || [ "$FORCE_INSTALL_DEPS" -eq 1 ]; }; then
                run_privileged zypper --non-interactive install libvulkan1-32bit libvulkan_radeon-32bit || warn "optional 32-bit RADV package skipped"
            fi
            ;;
        void)
            case "$profile" in
                bootstrap)
                    run_privileged xbps-install -Sy curl ca-certificates tar gzip ;;
                runtime)
                    run_privileged xbps-install -Sy curl ca-certificates tar gzip libdrm vulkan-loader mesa-vulkan-radeon Vulkan-Tools ;;
                build)
                    run_privileged xbps-install -Sy base-devel cmake pkg-config python3 git curl ca-certificates tar gzip libdrm-devel vulkan-loader vulkan-headers mesa-vulkan-radeon glslang libxcb-devel libX11-devel wayland-devel Vulkan-Tools ;;
            esac
            if [ "$ARCH" = "x86_64" ] && { [ "$want_32" -eq 1 ] || [ "$FORCE_INSTALL_DEPS" -eq 1 ]; }; then
                run_privileged xbps-install -Sy void-repo-multilib && run_privileged xbps-install -Sy vulkan-loader-32bit mesa-vulkan-radeon-32bit || warn "optional 32-bit RADV package skipped"
            fi
            ;;
        gentoo)
            case "$profile" in
                bootstrap)
                    run_privileged emerge --noreplace net-misc/curl app-arch/tar app-arch/gzip ;;
                runtime)
                    run_privileged emerge --noreplace x11-libs/libdrm media-libs/vulkan-loader media-libs/mesa dev-util/vulkan-tools ;;
                build)
                    run_privileged emerge --noreplace dev-build/cmake dev-util/pkgconf dev-lang/python dev-vcs/git x11-libs/libdrm media-libs/vulkan-loader dev-util/vulkan-headers media-libs/mesa dev-util/glslang x11-libs/libxcb x11-libs/libX11 dev-libs/wayland dev-util/vulkan-tools ;;
            esac
            ;;
        alpine)
            case "$profile" in
                bootstrap)
                    run_privileged apk add curl ca-certificates tar gzip ;;
                runtime)
                    run_privileged apk add curl ca-certificates tar gzip libdrm vulkan-loader mesa-vulkan-ati vulkan-tools ;;
                build)
                    run_privileged apk add build-base linux-headers cmake pkgconf python3 git curl ca-certificates tar gzip libdrm-dev vulkan-loader-dev vulkan-headers mesa-vulkan-ati glslang libxcb-dev libx11-dev wayland-dev vulkan-tools ;;
            esac
            ;;
        solus)
            case "$profile" in
                bootstrap)
                    run_privileged eopkg install -y curl ca-certs tar gzip ;;
                runtime)
                    run_privileged eopkg install -y curl tar gzip libdrm vulkan mesalib vulkan-tools ;;
                build)
                    run_privileged eopkg install -y -c system.devel
                    run_privileged eopkg install -y cmake pkg-config python3 git curl tar gzip libdrm-devel vulkan vulkan-devel vulkan-headers mesalib glslang libxcb-devel libx11-devel wayland-devel vulkan-tools ;;
            esac
            ;;
    esac
    ok "packages installed for $DISTRO_NAME"
    return 0
}

ensure_bootstrap_tools() {
    local need_net="${1:-1}" need_tar="${2:-1}" missing_boot=()
    if [ "$need_net" -eq 1 ]; then
        if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then
            missing_boot+=("curl/wget")
        fi
    fi
    if [ "$need_tar" -eq 1 ]; then
        command -v tar >/dev/null 2>&1 || missing_boot+=("tar")
        command -v gzip >/dev/null 2>&1 || missing_boot+=("gzip")
    fi
    if [ ${#missing_boot[@]} -gt 0 ]; then
        install_distro_packages bootstrap || die "missing tools (${missing_boot[*]}) required to download/extract packages"
    fi
}

ensure_runtime_deps() {
    local missing_rt=()
    find_shared_lib libvulkan.so.1 64 >/dev/null 2>&1 || missing_rt+=("libvulkan.so.1 (Vulkan loader)")
    find_radv_lib 64 >/dev/null 2>&1 || missing_rt+=("libvulkan_radeon.so (64-bit Mesa RADV)")
    find_shared_lib libdrm_amdgpu.so.1 64 >/dev/null 2>&1 || missing_rt+=("libdrm_amdgpu.so.1 (libdrm)")

    if [ ${#missing_rt[@]} -gt 0 ] || [ "$FORCE_INSTALL_DEPS" -eq 1 ]; then
        if [ "$ACQUIRE_MODE" = "source" ]; then
            install_distro_packages build || true
            FORCE_INSTALL_DEPS=0
        else
            install_distro_packages runtime || true
            FORCE_INSTALL_DEPS=0
        fi
    fi

    local vk_lib radv64 drm_lib
    vk_lib="$(find_shared_lib libvulkan.so.1 64 2>/dev/null || true)"
    [ -n "$vk_lib" ] || die "Vulkan loader (libvulkan.so.1) not found. Install with: $(distro_runtime_dep_hint)"
    ok "Vulkan loader: $vk_lib"

    radv64="$(find_radv_lib 64 2>/dev/null || true)"
    if [ -n "$radv64" ]; then
        ok "64-bit Mesa RADV: $radv64"
    else
        warn "64-bit Mesa RADV (libvulkan_radeon.so) not found! Driver requires RADV at runtime."
        say "Install with: $(distro_runtime_dep_hint)"
    fi

    local radv32
    radv32="$(find_radv_lib 32 2>/dev/null || true)"
    if [ -n "$radv32" ]; then
        ok "32-bit Mesa RADV: $radv32"
    else
        say "${C_DIM}32-bit Mesa RADV: not installed (optional; only needed for 32-bit games)${C_RESET}"
    fi

    drm_lib="$(find_shared_lib libdrm_amdgpu.so.1 64 2>/dev/null || true)"
    if [ -n "$drm_lib" ]; then
        ok "libdrm_amdgpu: $drm_lib"
    else
        warn "libdrm_amdgpu.so.1 not found (needed for hardware async SDMA)"
    fi
}

has_drm_headers() {
    if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists libdrm_amdgpu 2>/dev/null; then
        return 0
    fi
    [ -f /usr/include/libdrm/amdgpu.h ] || [ -f /usr/include/drm/amdgpu.h ] || [ -f /usr/local/include/libdrm/amdgpu.h ]
}

has_wsi_headers() {
    if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists x11 xcb wayland-client 2>/dev/null; then
        return 0
    fi
    [ -f /usr/include/X11/Xlib.h ] && [ -f /usr/include/xcb/xcb.h ] && [ -f /usr/include/wayland-client.h ]
}

find_cxx_compiler() {
    local cxx
    for cxx in "${CXX:-}" g++ clang++ c++; do
        [ -n "$cxx" ] && command -v "$cxx" >/dev/null 2>&1 && { printf '%s\n' "$cxx"; return 0; }
    done
    return 1
}

ensure_build_deps() {
    if [ "$FAMILY" = "nixos" ]; then
        command -v nix-shell >/dev/null 2>&1 && return 0
    fi
    local missing_bld=()
    command -v cmake >/dev/null 2>&1 || missing_bld+=("cmake")
    command -v python3 >/dev/null 2>&1 || missing_bld+=("python3")
    find_cxx_compiler >/dev/null 2>&1 || missing_bld+=("g++/clang++")
    if ! command -v make >/dev/null 2>&1 && ! command -v ninja >/dev/null 2>&1; then
        missing_bld+=("make/ninja")
    fi
    has_drm_headers || missing_bld+=("libdrm-dev(amdgpu.h)")
    has_wsi_headers || missing_bld+=("wsi-headers(Xlib.h/xcb.h/wayland-client.h)")
    if [ ! -f /usr/include/vulkan/vk_icd.h ] && [ ! -f /usr/local/include/vulkan/vk_icd.h ] && ! command -v git >/dev/null 2>&1; then
        missing_bld+=("vulkan-headers or git")
    fi

    if [ ${#missing_bld[@]} -gt 0 ]; then
        info "Missing source-build dependencies: ${missing_bld[*]}"
        install_distro_packages build || true
    fi

    local still_missing=()
    command -v cmake >/dev/null 2>&1 || still_missing+=("cmake")
    command -v python3 >/dev/null 2>&1 || still_missing+=("python3")
    find_cxx_compiler >/dev/null 2>&1 || still_missing+=("c++-compiler")
    if [ ${#still_missing[@]} -gt 0 ]; then
        die "missing build tools (${still_missing[*]}). Install with: $(distro_build_dep_hint)"
    fi
}

# ------------------------------------------------ network & checksum utilities
download_url() {
    local url="$1" dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --connect-timeout 10 --retry 2 -o "$dest" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -q --timeout=15 --tries=2 -O "$dest" "$url"
    else
        return 1
    fi
}

compute_sha256() {
    local file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$file" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$file" | awk '{print $1}'
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 "$file" | awk '{print $NF}'
    elif command -v python3 >/dev/null 2>&1; then
        python3 -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$file"
    else
        echo ""
    fi
}

# Verify a candidate libvulkan_d500_crossfire.so loads cleanly on THIS host distro
verify_binary_abi() {
    local so_file="$1"
    [ -f "$so_file" ] || return 1
    local expected_bits="64"
    [ "$(elf_bits_sh "$so_file" 2>/dev/null || echo 0)" = "$expected_bits" ] || return 1

    # ldd -r verifies both DT_NEEDED library resolution AND GLIBC_*/GLIBCXX_* symbol relocations!
    if command -v ldd >/dev/null 2>&1; then
        local ldd_out
        ldd_out="$(ldd -r "$so_file" 2>&1 || true)"
        case "$ldd_out" in
            *"not found"*|*"undefined symbol"*|*"version \`GLIBC_"*|*"version \`GLIBCXX_"*|*"not a dynamic executable"*)
                [ "$VERBOSE" -eq 1 ] && printf '%s\n' "$ldd_out" >&2
                return 1
                ;;
        esac
    fi

    # Optional dlopen + ICD symbol export check when python3 is present
    if command -v python3 >/dev/null 2>&1; then
        python3 - "$so_file" <<'PY' >/dev/null 2>&1 || return 1
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
getattr(lib, "vk_icdNegotiateLoaderICDInterfaceVersion")
getattr(lib, "vk_icdGetInstanceProcAddr")
getattr(lib, "vk_icdGetPhysicalDeviceProcAddr")
PY
    fi
    return 0
}

# ------------------------------------------------------- session wiring helpers
MARKER_BEGIN="# >>> d500-crossfire >>>"
MARKER_END="# <<< d500-crossfire <<<"

strip_marker_block() {
    local file="$1"
    [ -f "$file" ] || return 0
    grep -qF "$MARKER_BEGIN" "$file" 2>/dev/null || return 0
    awk -v b="$MARKER_BEGIN" -v e="$MARKER_END" '
        $0 == b { skip = 1; next }
        skip && $0 == e { skip = 0; next }
        !skip { print }
    ' "$file" > "${file}.tmp.$$" && mv -f "${file}.tmp.$$" "$file"
    fix_target_ownership "$file"
    ok "cleaned session block from $file"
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
    fix_target_ownership "$(dirname "$file")"
    fix_target_ownership "$file"
    ok "wired $file $SYM_ARR $snippet_path"
}

is_real_user_home() {
    [ "${D500_CF_SKIP_LIVE_SESSION:-0}" = "1" ] && return 1
    local pw_home=""
    if command -v getent >/dev/null 2>&1; then
        pw_home="$(getent passwd "$TARGET_USER" 2>/dev/null | cut -d: -f6 || true)"
    fi
    [ -z "$pw_home" ] || [ "$TARGET_HOME" = "$pw_home" ]
}

remove_session_hooks() {
    local removed=0
    for f in \
        "$TARGET_HOME/.config/uwsm/env.d/50-d500-crossfire" \
        "$TARGET_HOME/.config/environment.d/50-d500-crossfire.conf" \
        "$TARGET_HOME/.config/plasma-workspace/env/50-d500-crossfire.sh" \
        "$TARGET_HOME/.config/d500-crossfire/env.sh"; do
        if [ -e "$f" ]; then
            rm -f "$f"
            ok "removed $f"
            removed=1
        fi
    done
    rmdir "$TARGET_HOME/.config/d500-crossfire" 2>/dev/null || true
    for rc in "$TARGET_HOME/.xsessionrc" "$TARGET_HOME/.profile"; do
        if [ -f "$rc" ] && grep -qF "$MARKER_BEGIN" "$rc" 2>/dev/null; then
            strip_marker_block "$rc"
            removed=1
        fi
    done
    if [ "$RUNNING_AS_ROOT" -eq 0 ] && is_real_user_home && command -v systemctl >/dev/null 2>&1; then
        systemctl --user unset-environment VK_DRIVER_FILES VK_ICD_FILENAMES \
            NODEVICE_SELECT MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE \
            D500_CF_MODE D500_CF_PACE D500_CF_STATS 2>/dev/null || true
    fi
    if [ "$RUNNING_AS_ROOT" -eq 0 ] && is_real_user_home && command -v flatpak >/dev/null 2>&1 && flatpak info com.valvesoftware.Steam >/dev/null 2>&1; then
        local fp_ov
        fp_ov="$(flatpak override --user --show com.valvesoftware.Steam 2>/dev/null || true)"
        case "$fp_ov" in
            *d500_crossfire_icd.json*)
                flatpak override --user \
                    --nofilesystem="$INSTALL_PREFIX" \
                    --unset-env=VK_DRIVER_FILES \
                    --unset-env=NODEVICE_SELECT \
                    --unset-env=MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE \
                    --unset-env=D500_CF_MODE \
                    --unset-env=D500_CF_PACE \
                    com.valvesoftware.Steam 2>/dev/null && ok "removed Flatpak Steam override" || true
                removed=1
                ;;
        esac
    fi
    return $((removed == 0))
}

check_stray_backups() {
    local dir="$1"
    [ -d "$dir" ] || return 0
    local stray
    stray="$(find "$dir" -maxdepth 1 -type f \( -name '*.bak*' -o -name '*~' -o -name '*.orig' -o -name '*.save' \) 2>/dev/null | head -5 || true)"
    if [ -n "$stray" ]; then
        warn "backup files in $dir are ALSO sourced and can silently override settings:"
        while IFS= read -r s; do say "  $s"; done <<< "$stray"
        warn "move backups outside $dir (e.g. ~/.config/d500-crossfire-backups/)"
    fi
}

wire_user_session() {
    local manifest_64="$1" manifest_32="$2" mode="$3"
    local icds="$manifest_64:$manifest_32"

    # Always write canonical shell snippet so CLI tools & non-systemd hooks share one source of truth
    local snippet_dir="$TARGET_HOME/.config/d500-crossfire"
    local snippet="$snippet_dir/env.sh"
    mkdir -p "$snippet_dir"
    cat > "$snippet" <<EOF
# D500-CrossFire virtual dual-GPU Vulkan ICD - managed by install.sh
# Run 'd500-cf disable' or 'd500-cf uninstall' to revert cleanly to stock Mesa RADV.
export VK_DRIVER_FILES="$icds"
export VK_ICD_FILENAMES="$icds"
export NODEVICE_SELECT=1
export MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
export D500_CF_MODE=$mode
export D500_CF_PACE=1
export D500_CF_STATS=0
case ":\${PATH:-}:" in
    *":$BIN_DIR:"*) ;;
    *) export PATH="$BIN_DIR\${PATH:+:\$PATH}" ;;
esac
EOF
    fix_target_ownership "$snippet_dir"

    if [ -d "$TARGET_HOME/.config/uwsm" ]; then
        local envdir="$TARGET_HOME/.config/uwsm/env.d"
        local envfile="$envdir/50-d500-crossfire"
        mkdir -p "$envdir"
        check_stray_backups "$envdir"
        cat > "$envfile" <<EOF
# D500-CrossFire virtual dual-GPU Vulkan ICD - managed by install.sh
# Run 'd500-cf disable' or 'd500-cf uninstall' to revert to stock Mesa RADV.
# NOTE: uwsm sources every file in this directory in filename order; keep backups elsewhere.
export VK_DRIVER_FILES="$icds"
export VK_ICD_FILENAMES="$icds"
export NODEVICE_SELECT=1
export MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
export D500_CF_MODE=$mode
export D500_CF_PACE=1
export D500_CF_STATS=0
case ":\${PATH:-}:" in
    *":$BIN_DIR:"*) ;;
    *) export PATH="$BIN_DIR\${PATH:+:\$PATH}" ;;
esac
EOF
        fix_target_ownership "$envdir"
        ok "configured uwsm session ($envfile)"
    else
        ok "wrote session profile ($snippet)"

        # 1. systemd user environment.d (GNOME, KDE Wayland, Sway, Cosmic, Niri)
        if [ -d /run/systemd/system ] || command -v systemctl >/dev/null 2>&1; then
            local sd_dir="$TARGET_HOME/.config/environment.d"
            local sd_file="$sd_dir/50-d500-crossfire.conf"
            mkdir -p "$sd_dir"
            check_stray_backups "$sd_dir"
            cat > "$sd_file" <<EOF
# D500-CrossFire virtual dual-GPU Vulkan ICD - managed by install.sh
VK_DRIVER_FILES=$icds
VK_ICD_FILENAMES=$icds
NODEVICE_SELECT=1
MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
D500_CF_MODE=$mode
D500_CF_PACE=1
D500_CF_STATS=0
PATH=$BIN_DIR:\$PATH
EOF
            fix_target_ownership "$sd_dir"
            ok "configured systemd user environment ($sd_file)"
        fi

        # 2. KDE Plasma workspace hook (covers Plasma Wayland & X11)
        if [ -d "$TARGET_HOME/.config/plasma-workspace" ] || command -v plasmashell >/dev/null 2>&1 || [ "${XDG_CURRENT_DESKTOP:-}" = "KDE" ]; then
            local kde_dir="$TARGET_HOME/.config/plasma-workspace/env"
            local kde_file="$kde_dir/50-d500-crossfire.sh"
            mkdir -p "$kde_dir"
            cat > "$kde_file" <<EOF
# D500-CrossFire KDE Plasma session hook - managed by install.sh
[ -r "$snippet" ] && . "$snippet"
EOF
            fix_target_ownership "$kde_dir"
            ok "configured KDE Plasma session ($kde_file)"
        fi

        # 3. Debian / Ubuntu / Mint X11 sessions
        if [ -f /etc/debian_version ] && { [ "${XDG_SESSION_TYPE:-}" = "x11" ] || [ -d /etc/X11/Xsession.d ] || [ -f "$TARGET_HOME/.xsessionrc" ]; }; then
            upsert_marker_block "$TARGET_HOME/.xsessionrc" "$snippet"
        fi

        # 4. Non-systemd distros (Void runit, Gentoo/Alpine/Artix OpenRC/dinit/s6) or TTY/startx logins
        if [ ! -d /run/systemd/system ]; then
            upsert_marker_block "$TARGET_HOME/.profile" "$snippet"
        fi
    fi

    # Push live environment variables into active systemd / D-Bus user activation environment
    if [ "$RUNNING_AS_ROOT" -eq 0 ] && is_real_user_home && [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then
        systemctl --user set-environment VK_DRIVER_FILES="$icds" VK_ICD_FILENAMES="$icds" \
            NODEVICE_SELECT=1 MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 \
            D500_CF_MODE="$mode" D500_CF_PACE=1 D500_CF_STATS=0 2>/dev/null \
            && ok "updated active systemd user environment" || true
    fi
    if [ "$RUNNING_AS_ROOT" -eq 0 ] && is_real_user_home && command -v dbus-update-activation-environment >/dev/null 2>&1; then
        VK_DRIVER_FILES="$icds" VK_ICD_FILENAMES="$icds" \
        NODEVICE_SELECT=1 MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 \
        D500_CF_MODE="$mode" D500_CF_PACE=1 D500_CF_STATS=0 \
            dbus-update-activation-environment --systemd \
            VK_DRIVER_FILES VK_ICD_FILENAMES NODEVICE_SELECT \
            MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE D500_CF_MODE D500_CF_PACE D500_CF_STATS \
            2>/dev/null || true
    fi

    # Auto-configure Flatpak Steam sandbox if installed
    if [ "$RUNNING_AS_ROOT" -eq 0 ] && is_real_user_home && command -v flatpak >/dev/null 2>&1 && flatpak info com.valvesoftware.Steam >/dev/null 2>&1; then
        local fp_root
        fp_root="$(dirname "$manifest_64")"
        if flatpak override --user \
            --filesystem="$fp_root:ro" \
            --env=VK_DRIVER_FILES="$icds" \
            --env=NODEVICE_SELECT=1 \
            --env=MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 \
            --env=D500_CF_MODE="$mode" \
            --env=D500_CF_PACE=1 \
            com.valvesoftware.Steam 2>/dev/null; then
            ok "configured Flatpak Steam sandbox automatically"
        else
            warn "Flatpak Steam detected; grant access manually with:"
            say "flatpak override --user --filesystem=\"$fp_root:ro\" --env=VK_DRIVER_FILES=\"$icds\" --env=NODEVICE_SELECT=1 --env=MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 --env=D500_CF_MODE=$mode --env=D500_CF_PACE=1 com.valvesoftware.Steam"
        fi
    fi
}

# ------------------------------------ quick actions: uninstall / disable / enable
if [ "$ACTION" = "disable_session" ]; then
    step_header "1/1" "Disabling global desktop session hooks"
    remove_session_hooks || info "no active global session hooks found"
    say ""
    say "Driver files remain installed in $INSTALL_PREFIX."
    say "You can still launch individual games with: d500-cf run <command>"
    say "Log out and back in for running desktop sessions to revert to stock Mesa RADV."
    exit 0
fi

if [ "$ACTION" = "uninstall" ]; then
    step_header "1/2" "Removing user session & Flatpak hooks"
    remove_session_hooks || info "no user session hooks found"

    step_header "2/2" "Removing installed user files"
    removed_files=0
    for cmd_link in d500-cf d500-cf-run d500-cf-gl d500-cf-doctor; do
        if [ -L "$BIN_DIR/$cmd_link" ] || [ -f "$BIN_DIR/$cmd_link" ]; then
            rm -f "$BIN_DIR/$cmd_link"
            ok "removed $BIN_DIR/$cmd_link"
            removed_files=1
        fi
    done
    # Only delete INSTALL_PREFIX if it is NOT a git/source repository checkout!
    XDG_DEFAULT_PREFIX="${CUSTOM_PREFIX:-$(resolve_xdg_data_dir)/d500-crossfire}"
    if [ -d "$XDG_DEFAULT_PREFIX" ] && [ ! -f "$XDG_DEFAULT_PREFIX/CMakeLists.txt" ] && [ ! -d "$XDG_DEFAULT_PREFIX/.git" ]; then
        rm -rf "$XDG_DEFAULT_PREFIX"
        ok "removed $XDG_DEFAULT_PREFIX"
        removed_files=1
    elif [ "$CONTEXT" = "repo" ]; then
        info "kept source repository checkout at $REPO_ROOT untouched"
    fi
    [ "$removed_files" -eq 1 ] || info "no installed user binaries found to remove"
    printf '\n%sUninstalled cleanly.%s Log out and back in so running apps revert to stock Mesa RADV.\n' "$C_GREEN$C_BOLD" "$C_RESET"
    exit 0
fi

if [ "$ACTION" = "enable_only" ]; then
    MF_64="$INSTALL_PREFIX/d500_crossfire_icd.json"
    MF_32="$INSTALL_PREFIX/radeon_icd_i386.json"
    if [ ! -f "$MF_64" ] && [ "$CONTEXT" = "repo" ] && [ -f "$REPO_ROOT/d500_crossfire_icd.json" ]; then
        MF_64="$REPO_ROOT/d500_crossfire_icd.json"
        MF_32="$REPO_ROOT/build/radeon_icd_i386.json"
        [ -f "$MF_32" ] || MF_32="$REPO_ROOT/radeon_icd_i386.json"
    fi
    [ -f "$MF_64" ] || die "driver is not installed at $MF_64 yet; run install.sh without --enable-only first"
    step_header "1/1" "Enabling D500-CrossFire globally (mode: $DEFAULT_CF_MODE)"
    wire_user_session "$MF_64" "$MF_32" "$DEFAULT_CF_MODE"
    printf '\n%sEnabled.%s Log out and back in so desktop launchers pick up the driver.\n' "$C_GREEN$C_BOLD" "$C_RESET"
    exit 0
fi

# ==============================================================================
# Full Installation / Check Pipeline
# ==============================================================================
printf '\n%sD500-CrossFire Dual-GPU Vulkan Driver Setup%s %s(%s)%s\n' \
    "$C_BOLD$C_CYAN" "$C_RESET" "$C_DIM" "$DRIVER_VERSION" "$C_RESET"
printf '%sSystem: %s • Arch: %s (%s) • Mode: %s%s\n' \
    "$C_DIM" "$DISTRO_NAME" "$ARCH" "$LIBC_FLAVOR" "$DEFAULT_CF_MODE" "$C_RESET"

# ---------------------------------------------- [1/5] Hardware & Runtime Checks
step_header "1/5" "Inspecting system, GPUs, and runtime dependencies"

amd_gpu_name() {
    case "${1,,}" in
        0x6798) echo "AMD Radeon HD 7970 / R9 280X / FirePro D700 (Tahiti XT)" ;;
        0x679a) echo "AMD Radeon HD 7950 / FirePro D500 (Tahiti PRO)" ;;
        0x679e) echo "AMD FirePro D500 / Radeon HD 7870 XT (Tahiti LE)" ;;
        0x6810) echo "AMD FirePro D300 / Radeon R9 270X (Pitcairn XT)" ;;
        0x67b0|0x67b1) echo "AMD Radeon R9 290/290X / 390 (Hawaii)" ;;
        0x67df) echo "AMD Radeon RX 470/480/570/580 (Polaris 10)" ;;
        *)      echo "AMD Radeon GPU ($1)" ;;
    esac
}

amd_gpus=0
amd_dev_ids=()
amd_gpu_lines=()
for vfile in /sys/class/drm/card[0-9]*/device/vendor; do
    [ -r "$vfile" ] || continue
    ven="$(tr -d '[:space:]' < "$vfile" 2>/dev/null || true)"
    if [ "$ven" = "0x1002" ]; then
        amd_gpus=$((amd_gpus + 1))
        devdir="$(dirname "$vfile")"
        did=""
        [ -r "$devdir/device" ] && did="$(tr -d '[:space:]' < "$devdir/device" 2>/dev/null || true)"
        pci_slot=""
        [ -r "$devdir/uevent" ] && pci_slot="$(sed -n 's/^PCI_SLOT_NAME=//p' "$devdir/uevent" 2>/dev/null | head -1)"
        if [ -n "$did" ]; then
            already=0
            for existing in "${amd_dev_ids[@]:-}"; do
                [ "$existing" = "$did" ] && already=1
            done
            [ "$already" -eq 0 ] && amd_dev_ids+=("$did")
            amd_gpu_lines+=("$(amd_gpu_name "$did")${pci_slot:+ (PCI $pci_slot)}")
        fi
    fi
done
if [ "$amd_gpus" -eq 0 ] && command -v lspci >/dev/null 2>&1; then
    amd_gpus="$(lspci -nn 2>/dev/null | grep -Ei 'vga|3d|display' | grep -ciE 'amd|ati' || true)"
fi

if [ "${amd_gpus:-0}" -ge 2 ]; then
    ok "Detected $amd_gpus AMD GPUs:"
    for gl in "${amd_gpu_lines[@]:-}"; do
        [ -n "$gl" ] && say "${C_DIM}$SYM_INFO $gl${C_RESET}"
    done
    if [ "${#amd_dev_ids[@]}" -gt 1 ]; then
        warn "GPU PCI device IDs differ (${amd_dev_ids[*]}); dual-GPU fusion expects 2 identical GPUs"
    fi
else
    warn "Detected ${amd_gpus:-0} AMD GPU(s); dual-GPU fusion requires 2 identical AMD GPUs"
    if [ "$FORCE_GPU" -eq 0 ] && [ "$ACTION" != "check" ]; then
        if ! confirm_prompt "Proceed with installation anyway?" "N"; then
            die "installation cancelled (re-run with --force to install on single-GPU / test machines)"
        fi
    fi
fi

ensure_runtime_deps

# Verify /dev/dri/renderD* access and offer automatic group fix if blocked
render_nodes=(/dev/dri/renderD*)
if [ -e "${render_nodes[0]:-}" ]; then
    blocked_node=""
    for rn in "${render_nodes[@]}"; do
        if [ "$RUNNING_AS_ROOT" -eq 0 ] && { [ ! -r "$rn" ] || [ ! -w "$rn" ]; }; then
            blocked_node="$rn"; break
        fi
    done
    if [ -n "$blocked_node" ]; then
        warn "No read/write permission on $blocked_node for user '$TARGET_USER'"
        if [ "$AUTO_INSTALL_DEPS" -eq 1 ] && confirm_prompt "Add '$TARGET_USER' to 'render' and 'video' groups automatically?" "Y"; then
            groups_to_add=""
            grep -q '^render:' /etc/group 2>/dev/null && groups_to_add="render"
            grep -q '^video:' /etc/group 2>/dev/null && groups_to_add="${groups_to_add:+$groups_to_add,}video"
            if [ -n "$groups_to_add" ]; then
                run_privileged usermod -aG "$groups_to_add" "$TARGET_USER" \
                    && ok "added '$TARGET_USER' to $groups_to_add (re-login required)" \
                    || warn "could not modify user groups automatically"
            fi
        else
            say "Fix manually: sudo usermod -aG render,video \"$TARGET_USER\" && log out/in"
        fi
    else
        ok "Render nodes accessible (${render_nodes[*]})"
    fi
fi

# ---------------------------------- [2/5] Acquire Prebuilt or Build from Source
step_header "2/5" "Acquiring D500-CrossFire driver binary"

STAGED_ROOT="$WORK_TMP/staged"
mkdir -p "$STAGED_ROOT/lib" "$STAGED_ROOT/bin" "$STAGED_ROOT/share/d500-crossfire" "$STAGED_ROOT/scripts"
CHOSEN_METHOD=""
RESOLVED_VERSION="$DRIVER_VERSION"

stage_from_extracted_bundle() {
    local bdir="$1"
    [ -f "$bdir/lib/libvulkan_d500_crossfire.so" ] || return 1
    if ! verify_binary_abi "$bdir/lib/libvulkan_d500_crossfire.so"; then
        return 1
    fi
    cp -f "$bdir/lib/libvulkan_d500_crossfire.so" "$STAGED_ROOT/lib/libvulkan_d500_crossfire.so"
    chmod 0755 "$STAGED_ROOT/lib/libvulkan_d500_crossfire.so"
    if [ -f "$bdir/bin/cf-bench" ] && verify_binary_abi "$bdir/bin/cf-bench" 2>/dev/null; then
        cp -f "$bdir/bin/cf-bench" "$STAGED_ROOT/bin/cf-bench"
        chmod 0755 "$STAGED_ROOT/bin/cf-bench"
    fi
    for spv in "$bdir/share/d500-crossfire/shader.vert.spv" "$bdir/share/d500-crossfire/shader.frag.spv"; do
        [ -f "$spv" ] && cp -f "$spv" "$STAGED_ROOT/share/d500-crossfire/"
    done
    for doc in README.md LICENSE d500_crossfire_icd.json.in; do
        if [ -f "$bdir/$doc" ]; then
            cp -f "$bdir/$doc" "$STAGED_ROOT/share/d500-crossfire/"
        elif [ -f "$bdir/share/d500-crossfire/$doc" ]; then
            cp -f "$bdir/share/d500-crossfire/$doc" "$STAGED_ROOT/share/d500-crossfire/"
        fi
    done
    if [ -d "$bdir/scripts" ]; then
        cp -rf "$bdir/scripts/." "$STAGED_ROOT/scripts/"
    fi
    if [ -f "$bdir/VERSION" ]; then
        local bver
        bver="$(sed -n 's/^VERSION=//p' "$bdir/VERSION" | head -1)"
        [ -n "$bver" ] && RESOLVED_VERSION="$bver"
    fi
    return 0
}

stage_from_tarball() {
    local tarpath="$1"
    [ -f "$tarpath" ] || return 1
    ensure_bootstrap_tools 0 1
    local unpack_dir="$WORK_TMP/unpack"
    rm -rf "$unpack_dir" && mkdir -p "$unpack_dir"
    tar -xzf "$tarpath" -C "$unpack_dir" 2>/dev/null || return 1
    local sub
    for sub in "$unpack_dir"/* "$unpack_dir"; do
        if [ -d "$sub" ] && [ -f "$sub/lib/libvulkan_d500_crossfire.so" ]; then
            stage_from_extracted_bundle "$sub" && return 0
        fi
    done
    return 1
}

try_download_github_prebuilt() {
    # Prebuilt binaries target glibc Linux; musl (Alpine/Chimera) builds natively from source.
    if [ "$LIBC_FLAVOR" != "glibc" ]; then
        info "Detected $LIBC_FLAVOR libc ($DISTRO_NAME) — selecting native source build for ABI compatibility"
        return 1
    fi
    if [ "$FAMILY" = "nixos" ] && [ ! -e /lib64/ld-linux-x86-64.so.2 ]; then
        info "Detected NixOS without nix-ld — selecting native Nix build"
        return 1
    fi

    ensure_bootstrap_tools 1 1

    local base_url tar_name dl_tar dl_sums
    if [ -n "${D500_CF_RELEASE_BASE_URL:-}" ]; then
        base_url="${D500_CF_RELEASE_BASE_URL%/}"
        tar_name="d500-crossfire-linux-${ARCH}.tar.gz"
    elif [ -n "$REQ_VERSION" ]; then
        base_url="https://github.com/${GH_REPO}/releases/download/${REQ_VERSION}"
        tar_name="d500-crossfire-${REQ_VERSION}-linux-${ARCH}.tar.gz"
    else
        base_url="https://github.com/${GH_REPO}/releases/latest/download"
        tar_name="d500-crossfire-linux-${ARCH}.tar.gz"
    fi

    dl_tar="$WORK_TMP/$tar_name"
    dl_sums="$WORK_TMP/SHA256SUMS"

    info "Checking prebuilt binary release (${REQ_VERSION:-latest} for linux-${ARCH})..."
    if ! download_url "${base_url}/${tar_name}" "$dl_tar" 2>/dev/null; then
        # Fallback filename if versioned tag asset uses unversioned name
        if [ -n "$REQ_VERSION" ] && download_url "${base_url}/d500-crossfire-linux-${ARCH}.tar.gz" "$dl_tar" 2>/dev/null; then
            tar_name="d500-crossfire-linux-${ARCH}.tar.gz"
        else
            return 1
        fi
    fi

    if download_url "${base_url}/SHA256SUMS" "$dl_sums" 2>/dev/null && [ -s "$dl_sums" ]; then
        local expected_sha actual_sha
        expected_sha="$(awk -v f="$tar_name" '$2 == f || $2 == ("*" f) {print $1; exit}' "$dl_sums")"
        actual_sha="$(compute_sha256 "$dl_tar")"
        if [ -n "$expected_sha" ] && [ -n "$actual_sha" ]; then
            if [ "$expected_sha" != "$actual_sha" ]; then
                warn "SHA-256 checksum mismatch on downloaded prebuilt archive; rejecting"
                return 1
            fi
            ok "Verified SHA-256 checksum (${actual_sha:0:16}…)"
        fi
    fi

    if stage_from_tarball "$dl_tar"; then
        ok "Downloaded & ABI-verified prebuilt binary ($RESOLVED_VERSION, zero compilation needed)"
        return 0
    fi
    warn "Downloaded prebuilt binary did not match host libraries; falling back to source build"
    return 1
}

repo_has_fresh_build() {
    [ "$CONTEXT" = "repo" ] || return 1
    local so="$REPO_ROOT/build/libvulkan_d500_crossfire.so"
    [ -f "$so" ] || return 1
    local newer
    newer="$(find "$REPO_ROOT/src" "$REPO_ROOT/CMakeLists.txt" "$REPO_ROOT/scripts/gen_dispatch.py" -newer "$so" -type f 2>/dev/null | head -1 || true)"
    [ -z "$newer" ] || return 1
    verify_binary_abi "$so"
}

repo_has_uncommitted_src_changes() {
    [ "$CONTEXT" = "repo" ] || return 1
    command -v git >/dev/null 2>&1 || return 1
    [ -d "$REPO_ROOT/.git" ] || return 1
    local dirty
    dirty="$(git -C "$REPO_ROOT" status --porcelain -- src/ bench/ CMakeLists.txt scripts/gen_dispatch.py 2>/dev/null || true)"
    [ -n "$dirty" ]
}

# --- Attempt Prebuilt First (unless --from-source or dirty local C++ edits) ---
if [ -n "$LOCAL_TARBALL" ]; then
    stage_from_tarball "$LOCAL_TARBALL" || die "Failed to load or verify prebuilt archive: $LOCAL_TARBALL"
    CHOSEN_METHOD="prebuilt"
    ok "Loaded prebuilt binary from $LOCAL_TARBALL ($RESOLVED_VERSION)"
elif [ "$ACQUIRE_MODE" != "source" ]; then
    if [ "$CONTEXT" = "bundle" ] && [ "$UPDATE_MODE" -eq 0 ] && stage_from_extracted_bundle "$BUNDLE_ROOT"; then
        CHOSEN_METHOD="prebuilt"
        ok "Using bundled prebuilt binary ($RESOLVED_VERSION, zero compilation needed)"
    elif [ "$CONTEXT" = "repo" ] && [ "$UPDATE_MODE" -eq 0 ] && [ "$ACQUIRE_MODE" = "auto" ] && [ -f "$REPO_ROOT/dist/d500-crossfire-linux-${ARCH}.tar.gz" ] && ! repo_has_uncommitted_src_changes && stage_from_tarball "$REPO_ROOT/dist/d500-crossfire-linux-${ARCH}.tar.gz"; then
        CHOSEN_METHOD="prebuilt"
        ok "Using prebuilt release bundle from dist/ ($RESOLVED_VERSION, zero compilation needed)"
    elif [ "$CONTEXT" = "repo" ] && [ "$UPDATE_MODE" -eq 0 ] && [ "$ACQUIRE_MODE" = "auto" ] && repo_has_fresh_build; then
        CHOSEN_METHOD="local-build"
        cp -f "$REPO_ROOT/build/libvulkan_d500_crossfire.so" "$STAGED_ROOT/lib/libvulkan_d500_crossfire.so"
        if [ -f "$REPO_ROOT/build/cf-bench" ]; then
            cp -f "$REPO_ROOT/build/cf-bench" "$STAGED_ROOT/bin/cf-bench"
            chmod 0755 "$STAGED_ROOT/bin/cf-bench"
        fi
        [ -f "$REPO_ROOT/build/shader.vert.spv" ] && cp -f "$REPO_ROOT/build/shader.vert.spv" "$REPO_ROOT/build/shader.frag.spv" "$STAGED_ROOT/share/d500-crossfire/" 2>/dev/null || true
        for doc in README.md LICENSE d500_crossfire_icd.json.in; do
            [ -f "$REPO_ROOT/$doc" ] && cp -f "$REPO_ROOT/$doc" "$STAGED_ROOT/share/d500-crossfire/"
        done
        cp -rf "$REPO_ROOT/scripts/." "$STAGED_ROOT/scripts/"
        ok "Using existing up-to-date local build ($REPO_ROOT/build/libvulkan_d500_crossfire.so)"
    elif [ "$CONTEXT" = "repo" ] && [ "$ACQUIRE_MODE" = "auto" ] && repo_has_uncommitted_src_changes; then
        info "Local C++ modifications detected in $REPO_ROOT — building from local source"
    elif try_download_github_prebuilt; then
        CHOSEN_METHOD="prebuilt"
    elif [ "$ACQUIRE_MODE" = "prebuilt" ]; then
        die "No compatible prebuilt binary available for linux-${ARCH} (${REQ_VERSION:-latest}), and --prebuilt was specified"
    else
        info "No prebuilt release binary available for this target — switching to automatic source build"
    fi
fi

# --- Seamless Automatic Source-Build Path ---
BUILD_TEST_BIN=""
if [ -z "$CHOSEN_METHOD" ]; then
    CHOSEN_METHOD="source"
    SRC_ROOT=""
    BUILD_OUT=""

    if [ "$CONTEXT" = "repo" ] && [ "$UPDATE_MODE" -eq 0 ]; then
        SRC_ROOT="$REPO_ROOT"
        BUILD_OUT="$REPO_ROOT/build"
    else
        ensure_bootstrap_tools 1 1
        SRC_TAR="$WORK_TMP/source.tar.gz"
        SRC_UNPACK="$WORK_TMP/src-unpack"
        mkdir -p "$SRC_UNPACK"
        if [ -n "$REQ_VERSION" ]; then
            SRC_URL="https://github.com/${GH_REPO}/archive/refs/tags/${REQ_VERSION}.tar.gz"
        else
            SRC_URL="https://github.com/${GH_REPO}/archive/refs/heads/${GH_BRANCH}.tar.gz"
        fi
        run_logged "Downloading D500-CrossFire source archive (${REQ_VERSION:-$GH_BRANCH})" download_url "$SRC_URL" "$SRC_TAR" \
            || die "Failed to download source archive from $SRC_URL"
        tar -xzf "$SRC_TAR" -C "$SRC_UNPACK"
        SRC_ROOT="$(find "$SRC_UNPACK" -mindepth 1 -maxdepth 1 -type d | head -1)"
        [ -n "$SRC_ROOT" ] && [ -f "$SRC_ROOT/CMakeLists.txt" ] || die "Downloaded source archive did not contain CMakeLists.txt"
        BUILD_OUT="$WORK_TMP/build"
    fi

    JOBS="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
    PORT_FLAG="OFF"
    [ "$PORTABLE_BUILD" -eq 1 ] && PORT_FLAG="ON"

    if [ "$FAMILY" = "nixos" ] && [ -z "${IN_NIX_SHELL:-}" ] && command -v nix-shell >/dev/null 2>&1; then
        info "Building inside NixOS development environment (nix-shell)..."
        if [ -f "$SRC_ROOT/shell.nix" ]; then
            run_as_target_user nix-shell "$SRC_ROOT/shell.nix" --run \
                "cmake -S '$SRC_ROOT' -B '$BUILD_OUT' -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON && cmake --build '$BUILD_OUT' -j'$JOBS'"
        else
            run_as_target_user nix-shell -p cmake pkg-config python3 git shaderc vulkan-tools libdrm vulkan-headers vulkan-loader xorg.libxcb xorg.libX11 wayland --run \
                "cmake -S '$SRC_ROOT' -B '$BUILD_OUT' -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON && cmake --build '$BUILD_OUT' -j'$JOBS'"
        fi
    elif { [ "$FAMILY" = "immutable-ostree" ] || [ "$FAMILY" = "immutable-steamos" ]; } && ! find_cxx_compiler >/dev/null 2>&1; then
        if command -v podman >/dev/null 2>&1; then
            info "Immutable OS detected ($DISTRO_NAME) — compiling portable binary inside ephemeral Fedora container..."
            run_as_target_user podman run --rm -v "$SRC_ROOT:/src:ro,Z" -v "$BUILD_OUT:/build:Z" fedora:latest \
                bash -c "dnf install -y gcc-c++ make cmake pkgconf-pkg-config python3 git libdrm-devel vulkan-loader-devel vulkan-headers mesa-vulkan-drivers glslang libxcb-devel libX11-devel wayland-devel && cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release -DCF_PORTABLE_BINARY=ON -DBUILD_TESTING=ON && cmake --build /build -j$JOBS"
        else
            die "Immutable OS ($DISTRO_NAME) lacks host compilers and podman was not found; install a prebuilt release instead"
        fi
    else
        ensure_build_deps
        run_logged "Configuring CMake build (Release, C++20, LTO)" \
            run_as_target_user cmake -S "$SRC_ROOT" -B "$BUILD_OUT" \
                -DCMAKE_BUILD_TYPE=Release \
                -DCF_PORTABLE_BINARY="$PORT_FLAG" \
                -DBUILD_TESTING=ON
        run_logged "Compiling libvulkan_d500_crossfire.so ($JOBS parallel jobs)" \
            run_as_target_user cmake --build "$BUILD_OUT" -j"$JOBS"
    fi

    [ -f "$BUILD_OUT/libvulkan_d500_crossfire.so" ] || die "Build did not produce libvulkan_d500_crossfire.so"
    cp -f "$BUILD_OUT/libvulkan_d500_crossfire.so" "$STAGED_ROOT/lib/libvulkan_d500_crossfire.so"
    chmod 0755 "$STAGED_ROOT/lib/libvulkan_d500_crossfire.so"
    if [ -f "$BUILD_OUT/cf-bench" ]; then
        cp -f "$BUILD_OUT/cf-bench" "$STAGED_ROOT/bin/cf-bench"
        chmod 0755 "$STAGED_ROOT/bin/cf-bench"
        cp -f "$BUILD_OUT/shader.vert.spv" "$BUILD_OUT/shader.frag.spv" "$STAGED_ROOT/share/d500-crossfire/" 2>/dev/null || true
        ok "Built 3D scaling benchmark (cf-bench)"
    fi
    [ -x "$BUILD_OUT/cf-sync-test" ] && BUILD_TEST_BIN="$BUILD_OUT/cf-sync-test"
    for doc in README.md LICENSE d500_crossfire_icd.json.in; do
        [ -f "$SRC_ROOT/$doc" ] && cp -f "$SRC_ROOT/$doc" "$STAGED_ROOT/share/d500-crossfire/"
    done
    cp -rf "$SRC_ROOT/scripts/." "$STAGED_ROOT/scripts/"

    # Keep repo root manifest valid when built inside a git checkout
    if [ "$CONTEXT" = "repo" ] && [ "$BUILD_OUT" = "$REPO_ROOT/build" ]; then
        write_icd_manifests "$REPO_ROOT/build/libvulkan_d500_crossfire.so" \
            "$REPO_ROOT/d500_crossfire_icd.json" \
            "$REPO_ROOT/build/radeon_icd_i386.json"
        cp -f "$REPO_ROOT/d500_crossfire_icd.json" "$REPO_ROOT/build/d500_crossfire_icd.json"
        cp -f "$REPO_ROOT/build/radeon_icd_i386.json" "$REPO_ROOT/radeon_icd_i386.json"
        fix_target_ownership "$REPO_ROOT/build"
        fix_target_ownership "$REPO_ROOT/d500_crossfire_icd.json"
        fix_target_ownership "$REPO_ROOT/radeon_icd_i386.json"
    fi
fi

# Ensure helper scripts exist in staging even if run from a minimal local build
if [ ! -f "$STAGED_ROOT/scripts/d500-cf" ] && [ -n "$SCRIPT_DIR" ] && [ -d "$SCRIPT_DIR" ]; then
    for s in install.sh d500-cf d500-cf-run d500-cf-gl d500-cf-doctor detect_radv_icd.py; do
        [ -f "$SCRIPT_DIR/$s" ] && cp -f "$SCRIPT_DIR/$s" "$STAGED_ROOT/scripts/$s"
    done
fi

# ------------------------------------------------ [3/5] Verification & ABI Test
step_header "3/5" "Verifying driver integrity & ABI compatibility"

STAGED_SO="$STAGED_ROOT/lib/libvulkan_d500_crossfire.so"
[ -f "$STAGED_SO" ] || die "Staged driver library missing: $STAGED_SO"
SO_SIZE="$(wc -c < "$STAGED_SO" | tr -d '[:space:]')"

verify_binary_abi "$STAGED_SO" || die "Driver binary failed dynamic library / ABI check on $DISTRO_NAME"
ok "Verified ELF64 linkage & Vulkan ICD v5 exports (${SO_SIZE} bytes)"

if [ -n "$BUILD_TEST_BIN" ] && [ -x "$BUILD_TEST_BIN" ]; then
    test_out="$("$BUILD_TEST_BIN" 2>&1 || true)"
    case "$test_out" in
        *"0 failed checks"*) ok "Synchronization & VRAM-pool unit tests passed (0 failed checks)" ;;
        *) die "Unit tests failed: $test_out" ;;
    esac
elif [ "$CHOSEN_METHOD" = "local-build" ] && [ "$CONTEXT" = "repo" ] && [ -x "$REPO_ROOT/build/cf-sync-test" ]; then
    test_out="$("$REPO_ROOT/build/cf-sync-test" 2>&1 || true)"
    case "$test_out" in
        *"0 failed checks"*) ok "Synchronization & VRAM-pool unit tests passed (0 failed checks)" ;;
        *) die "Unit tests failed: $test_out" ;;
    esac
fi

if [ "$ACTION" = "check" ]; then
    # Smoke-test Vulkan loader against staged library inside temp directory
    CHECK_MF_64="$WORK_TMP/d500_crossfire_icd.json"
    CHECK_MF_32="$WORK_TMP/radeon_icd_i386.json"
    write_icd_manifests "$STAGED_SO" "$CHECK_MF_64" "$CHECK_MF_32"
    if command -v vulkaninfo >/dev/null 2>&1; then
        vk_dev="$(timeout 20 env D500_CF_FORCE_ALL=1 D500_CF_MODE="$DEFAULT_CF_MODE" \
            VK_DRIVER_FILES="$CHECK_MF_64" VK_ICD_FILENAMES="$CHECK_MF_64" \
            NODEVICE_SELECT=1 MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 \
            vulkaninfo --summary 2>/dev/null | grep 'deviceName' | head -1 | sed 's/.*= *//' || true)"
        [ -n "$vk_dev" ] && ok "Live Vulkan loader check: $vk_dev"
    fi
    printf '\n%sVerification succeeded (--check); no user files were modified.%s\n' "$C_GREEN$C_BOLD" "$C_RESET"
    exit 0
fi

# ------------------------------------ [4/5] Install Driver, Manifests & CLI Bin
step_header "4/5" "Installing driver & configuring user environment"

if [ "$IN_PLACE" -eq 1 ]; then
    FINAL_SO="$REPO_ROOT/build/libvulkan_d500_crossfire.so"
    if [ ! -f "$FINAL_SO" ]; then
        mkdir -p "$REPO_ROOT/build"
        cp -f "$STAGED_SO" "$FINAL_SO"
    fi
    FINAL_MF_64="$REPO_ROOT/d500_crossfire_icd.json"
    FINAL_MF_32="$REPO_ROOT/build/radeon_icd_i386.json"
    write_icd_manifests "$FINAL_SO" "$FINAL_MF_64" "$FINAL_MF_32"
    cp -f "$FINAL_MF_64" "$REPO_ROOT/build/d500_crossfire_icd.json"
    cp -f "$FINAL_MF_32" "$REPO_ROOT/radeon_icd_i386.json"
    INSTALLED_SCRIPTS_DIR="$REPO_ROOT/scripts"
    fix_target_ownership "$REPO_ROOT/build"
    fix_target_ownership "$FINAL_MF_64"
    fix_target_ownership "$REPO_ROOT/radeon_icd_i386.json"
    ok "Configured in-place repository driver ($FINAL_SO)"
else
    mkdir -p "$INSTALL_PREFIX/lib" "$INSTALL_PREFIX/bin" "$INSTALL_PREFIX/share/d500-crossfire" "$INSTALL_PREFIX/scripts"
    cp -f "$STAGED_SO" "$INSTALL_PREFIX/lib/libvulkan_d500_crossfire.so.new"
    chmod 0755 "$INSTALL_PREFIX/lib/libvulkan_d500_crossfire.so.new"
    mv -f "$INSTALL_PREFIX/lib/libvulkan_d500_crossfire.so.new" "$INSTALL_PREFIX/lib/libvulkan_d500_crossfire.so"

    if [ -f "$STAGED_ROOT/bin/cf-bench" ]; then
        cp -f "$STAGED_ROOT/bin/cf-bench" "$INSTALL_PREFIX/bin/cf-bench"
        chmod 0755 "$INSTALL_PREFIX/bin/cf-bench"
    fi
    for f in "$STAGED_ROOT/share/d500-crossfire"/*; do
        [ -f "$f" ] && cp -f "$f" "$INSTALL_PREFIX/share/d500-crossfire/"
    done
    for s in install.sh d500-cf d500-cf-run d500-cf-gl d500-cf-doctor detect_radv_icd.py; do
        if [ -f "$STAGED_ROOT/scripts/$s" ]; then
            cp -f "$STAGED_ROOT/scripts/$s" "$INSTALL_PREFIX/scripts/$s"
            chmod 0755 "$INSTALL_PREFIX/scripts/$s"
        fi
    done

    FINAL_SO="$INSTALL_PREFIX/lib/libvulkan_d500_crossfire.so"
    FINAL_MF_64="$INSTALL_PREFIX/d500_crossfire_icd.json"
    FINAL_MF_32="$INSTALL_PREFIX/radeon_icd_i386.json"
    write_icd_manifests "$FINAL_SO" "$FINAL_MF_64" "$FINAL_MF_32"

    cat > "$INSTALL_PREFIX/install-receipt.env" <<EOF
INSTALLED_VERSION=$RESOLVED_VERSION
INSTALL_METHOD=$CHOSEN_METHOD
INSTALLED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || echo unknown)
DEFAULT_MODE=$DEFAULT_CF_MODE
EOF
    INSTALLED_SCRIPTS_DIR="$INSTALL_PREFIX/scripts"
    fix_target_ownership "$INSTALL_PREFIX"
    ok "Installed driver & manifests to $INSTALL_PREFIX ($CHOSEN_METHOD)"
fi

# Install CLI commands into ~/.local/bin (d500-cf, d500-cf-run, d500-cf-gl, d500-cf-doctor)
mkdir -p "$BIN_DIR"
for cli in d500-cf d500-cf-run d500-cf-gl d500-cf-doctor; do
    if [ -f "$INSTALLED_SCRIPTS_DIR/$cli" ]; then
        chmod 0755 "$INSTALLED_SCRIPTS_DIR/$cli"
        ln -snf "$INSTALLED_SCRIPTS_DIR/$cli" "$BIN_DIR/$cli"
    fi
done
fix_target_ownership "$BIN_DIR"
ok "Installed CLI tools to $BIN_DIR (d500-cf, d500-cf-run, d500-cf-gl, d500-cf-doctor)"

if [ "$GLOBAL_SESSION" -eq 1 ]; then
    wire_user_session "$FINAL_MF_64" "$FINAL_MF_32" "$DEFAULT_CF_MODE"
else
    info "Skipped global desktop session wiring (--local-only)"
fi

# ---------------------------------------------- [5/5] Live End-to-End Smoke Test
step_header "5/5" "Running live Vulkan validation"

VKINFO_BIN="$(PATH="$PATH:/usr/sbin:/sbin" command -v vulkaninfo 2>/dev/null || true)"
if [ -n "$VKINFO_BIN" ]; then
    LIVE_ICDS="$FINAL_MF_64"
    radv32_chk="$(find_radv_lib 32 2>/dev/null || true)"
    [ -n "$radv32_chk" ] && LIVE_ICDS="$FINAL_MF_64:$FINAL_MF_32"
    FUSED_DEV="$(run_as_target_user timeout 25 env \
        D500_CF_FORCE_ALL=1 D500_CF_MODE="$DEFAULT_CF_MODE" \
        VK_DRIVER_FILES="$LIVE_ICDS" VK_ICD_FILENAMES="$LIVE_ICDS" \
        NODEVICE_SELECT=1 MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 \
        "$VKINFO_BIN" --summary 2>/dev/null | grep 'deviceName' | head -1 | sed 's/.*= *//' || true)"
    case "$FUSED_DEV" in
        *CrossFire-VK*)
            ok "Vulkan reports fused GPU: ${C_BOLD}$FUSED_DEV${C_RESET}"
            ;;
        "")
            info "Vulkan ICD ready (vulkaninfo device query skipped — no active display/render session)"
            ;;
        *)
            warn "Vulkan reported '$FUSED_DEV' during smoke check (run 'd500-cf doctor' to inspect)"
            ;;
    esac
else
    ok "ICD manifest verified: $FINAL_MF_64 $SYM_ARR $FINAL_SO"
fi

# -------------------------------------------------------------- Final Summary
printf '\n%s%s D500-CrossFire is installed and ready!%s\n' "$C_GREEN$C_BOLD" "$SYM_OK" "$C_RESET"
if [ "$GLOBAL_SESSION" -eq 1 ]; then
    printf '\n  %sNext step:%s %sLog out and back in%s so your desktop compositor and Steam pick up\n' \
        "$C_BOLD" "$C_RESET" "$C_BOLD$C_CYAN" "$C_RESET"
    printf '  the new session environment (no Steam launch options needed after re-login;\n'
    printf '  use %sProton 9.0%s for DX8–11 titles).\n' "$C_BOLD" "$C_RESET"
fi

case ":${PATH:-}:" in
    *":$BIN_DIR:"*) CLI_PREFIX="d500-cf" ;;
    *)              CLI_PREFIX="$BIN_DIR/d500-cf" ;;
esac

printf '\n  %sUseful commands:%s\n' "$C_BOLD" "$C_RESET"
printf '    %s status             Show active GPUs, mode, and session state\n' "$CLI_PREFIX"
printf '    %s doctor             Run full health & environment diagnostics\n' "$CLI_PREFIX"
printf '    %s mode <afr|sfr>     Switch between Alternate and Split Frame Rendering\n' "$CLI_PREFIX"
printf '    %s run <game>         Run any Vulkan app immediately (no re-login required)\n' "$CLI_PREFIX"
printf '    %s bench --compare    Benchmark 1-GPU vs 2-GPU FPS scaling\n' "$CLI_PREFIX"
printf '    %s uninstall          Revert cleanly to stock Mesa RADV at any time\n\n' "$CLI_PREFIX"
