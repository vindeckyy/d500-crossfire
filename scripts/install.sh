#!/usr/bin/env bash
# D500-CrossFire one-command setup.
#
#   ./scripts/install.sh              build, verify, and enable for this user
#   ./scripts/install.sh --uninstall  remove the session wiring (keeps the build)
#   ./scripts/install.sh --check      build and verify only, change nothing
#   ./scripts/install.sh --force      proceed even if the GPU topology looks wrong
#
# Never needs sudo. Writes only inside the build tree and one user config file.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE=install
FORCE=0
for a in "$@"; do
    case "$a" in
        --uninstall) MODE=uninstall ;;
        --check)     MODE=check ;;
        --force)     FORCE=1 ;;
        -h|--help)   sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $a (try --help)" >&2; exit 2 ;;
    esac
done

say()  { printf '  %s\n' "$*"; }
ok()   { printf '  \033[32mok\033[0m   %s\n' "$*"; }
warn() { printf '  \033[33mwarn\033[0m %s\n' "$*"; }
die()  { printf '  \033[31mfail\033[0m %s\n' "$*" >&2; exit 1; }
head_() { printf '\n\033[1m%s\033[0m\n' "$*"; }

# ---------------------------------------------------------------- env location
# uwsm env.d entries are shell, so they need `export`. systemd environment.d
# entries are plain KEY=value with no export and no expansion - different files.
pick_envdir() {
    if [ -d "$HOME/.config/uwsm" ]; then
        ENVDIR="$HOME/.config/uwsm/env.d"; ENVSTYLE=shell
    else
        ENVDIR="$HOME/.config/environment.d"; ENVSTYLE=systemd
    fi
    ENVFILE="$ENVDIR/50-d500-crossfire.conf"
    if [ "$ENVSTYLE" = shell ]; then ENVFILE="$ENVDIR/50-d500-crossfire"; fi
    return 0   # never leave a failing [ ] && as the function's exit status
}

# ------------------------------------------------------------------ uninstall
if [ "$MODE" = uninstall ]; then
    pick_envdir
    if [ -e "$ENVFILE" ]; then
        rm -f "$ENVFILE"; ok "removed $ENVFILE"
    else
        say "nothing to remove at $ENVFILE"
    fi
    say "the build in $ROOT/build is untouched; delete it by hand if you want"
    say "log out and back in for the change to take effect"
    exit 0
fi

head_ "1/5  Checking your machine"

[ -r /etc/os-release ] && . /etc/os-release
say "system: ${PRETTY_NAME:-unknown}"

missing=()
for bin in cmake g++ python3; do
    command -v "$bin" >/dev/null 2>&1 || missing+=("$bin")
done
[ ${#missing[@]} -eq 0 ] || die "missing build tools: ${missing[*]}  (Arch: sudo pacman -S --needed base-devel cmake python)"
ok "build tools present"

# NB: never `ldconfig | grep -q` here - grep exits at the first match, ldconfig
# takes SIGPIPE, and `set -o pipefail` then reports the pipeline as failed.
vk_hits="$(ldconfig -p 2>/dev/null | grep -c 'libvulkan\.so\.1' || true)"
if [ "${vk_hits:-0}" -eq 0 ]; then
    die "Vulkan loader not found (Arch: sudo pacman -S vulkan-icd-loader)"
fi
ok "Vulkan loader present"

# `|| true`: awk exits at the first match, ldconfig gets SIGPIPE, and
# pipefail would otherwise make this assignment fail under set -e.
RADV="$(ldconfig -p 2>/dev/null | awk '/libvulkan_radeon\.so/{print $NF; exit}' || true)"
[ -n "$RADV" ] || warn "libvulkan_radeon.so not found - Mesa RADV is required (Arch: sudo pacman -S vulkan-radeon)"
[ -n "$RADV" ] && ok "RADV present: $RADV"

DRM_AMDGPU="$(ldconfig -p 2>/dev/null | awk '/libdrm_amdgpu\.so/{print $NF; exit}' || true)"
[ -n "$DRM_AMDGPU" ] || warn "libdrm_amdgpu.so not found - hardware async SDMA needs libdrm (Arch: sudo pacman -S libdrm)"
[ -n "$DRM_AMDGPU" ] && ok "libdrm_amdgpu present: $DRM_AMDGPU"

# Hardware sanity: this driver fuses two *identical* AMD GPUs. It will run on a
# single GPU (SINGLE mode) but there is no benefit.
gpus="$(lspci -nn 2>/dev/null | grep -Ei 'vga|3d|display' | grep -ciE 'amd|ati' || true)"
if [ "${gpus:-0}" -ge 2 ]; then
    ok "$gpus AMD display devices detected"
else
    warn "found ${gpus:-0} AMD display device(s); fusing needs 2 identical GPUs"
    [ "$FORCE" = 1 ] || die "re-run with --force to continue anyway"
fi

head_ "2/5  Building"
cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$ROOT/build" -j"$(nproc)" >/dev/null
SO="$ROOT/build/libvulkan_d500_crossfire.so"
[ -f "$SO" ] || die "build did not produce $SO"
ok "built $(basename "$SO") ($(stat -c %s "$SO") bytes)"

if [ -f "$ROOT/build/cf-bench" ]; then ok "benchmark built (cf-bench)"; else warn "cf-bench not built (needs shaderc/libxcb; optional)"; fi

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

# A manifest whose library_path does not resolve is the single most common
# install failure, so check it explicitly.
MANIFEST="$ROOT/d500_crossfire_icd.json"
python3 - "$MANIFEST" <<'PY' || exit 1
import json, os, sys
m = json.load(open(sys.argv[1]))["ICD"]
lib = m["library_path"]
if not os.path.isfile(lib):
    sys.exit(f"manifest points at a missing library: {lib}")
print(f"  \033[32mok\033[0m   manifest -> {lib}")
PY

if [ "$MODE" = check ]; then
    head_ "Build verified; nothing was changed (--check)"
    say "to enable: $0"
    exit 0
fi

head_ "4/5  Enabling for this user"
pick_envdir
mkdir -p "$ENVDIR"

# Refuse to coexist with a stray backup in the same directory. uwsm sources
# every file here in filename order, so a leftover *.bak silently overrides the
# real settings - a failure that looks exactly like "the driver did nothing".
stray="$(find "$ENVDIR" -maxdepth 1 -type f ! -name "$(basename "$ENVFILE")" 2>/dev/null | head -5 || true)"
if [ -n "$stray" ]; then
    warn "other files in $ENVDIR are also sourced by uwsm:"
    printf '       %s\n' $stray
    warn "a *.bak here will override the values below - move it elsewhere"
fi

ICDS="$MANIFEST:$ROOT/radeon_icd_i386.json"
if [ "$ENVSTYLE" = shell ]; then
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
else
    cat > "$ENVFILE" <<EOF
# D500-CrossFire virtual dual-GPU Vulkan ICD - written by scripts/install.sh
# Remove this file (or run scripts/install.sh --uninstall) to revert to stock RADV.
VK_DRIVER_FILES=$ICDS
VK_ICD_FILENAMES=$ICDS
NODEVICE_SELECT=1
MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
D500_CF_MODE=afr
D500_CF_PACE=1
D500_CF_STATS=0
EOF
fi
ok "wrote $ENVFILE ($ENVSTYLE syntax)"

# Make it live for the current systemd user session too, where possible.
if command -v systemctl >/dev/null 2>&1; then
    systemctl --user set-environment VK_DRIVER_FILES="$ICDS" VK_ICD_FILENAMES="$ICDS" \
        NODEVICE_SELECT=1 MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 \
        D500_CF_MODE=afr D500_CF_PACE=1 D500_CF_STATS=0 2>/dev/null \
        && ok "applied to the current systemd user session" \
        || warn "could not update the systemd user session (a re-login will apply it)"
fi

head_ "5/5  Done"
say "Log out and back in so every app picks it up (an already-running"
say "compositor or Steam keeps its old environment)."
say ""
say "Then verify with:   ./scripts/d500-cf-doctor"
say "No Steam launch options are needed after re-login (D500_CF_MODE=afr and"
say "D500_CF_PACE=1 are enabled by default; use Proton 9.0 for DX8-11 titles)."
say ""
say "If a game ever stops working: rm \"$ENVFILE\"  and log back in."
