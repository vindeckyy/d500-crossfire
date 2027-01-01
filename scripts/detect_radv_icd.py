#!/usr/bin/env python3
"""Locate 64-bit or 32-bit Mesa RADV (libvulkan_radeon.so) across Linux distros.

Verifies actual ELF class (ELFCLASS64 vs ELFCLASS32) so multilib layouts where
/usr/lib/libvulkan_radeon.so is 32-bit (Fedora/RHEL/openSUSE/Gentoo) and layouts
where /usr/lib/libvulkan_radeon.so is 64-bit (Arch/Void/Alpine) are never mixed up.
"""
import argparse
import glob
import json
import os
import subprocess
import sys


def elf_bits(path: str) -> int:
    try:
        real = os.path.realpath(path)
        if not os.path.isfile(real):
            return 0
        with open(real, "rb") as f:
            hdr = f.read(5)
        if len(hdr) < 5 or hdr[:4] != b"\x7fELF":
            return 0
        if hdr[4] == 1:
            return 32
        if hdr[4] == 2:
            return 64
    except OSError:
        pass
    return 0


def candidates_from_manifests() -> list[str]:
    dirs = [
        "/run/opengl-driver/share/vulkan/icd.d",
        "/run/opengl-driver-32/share/vulkan/icd.d",
        "/etc/vulkan/icd.d",
        "/usr/local/share/vulkan/icd.d",
        "/usr/share/vulkan/icd.d",
    ]
    out: list[str] = []
    for d in dirs:
        for mf in sorted(glob.glob(os.path.join(d, "*radeon*.json"))):
            try:
                with open(mf, "r", encoding="utf-8") as f:
                    lib = json.load(f).get("ICD", {}).get("library_path", "")
                if not lib:
                    continue
                if os.path.isabs(lib):
                    out.append(lib)
            except (OSError, ValueError, KeyError):
                pass
    return out


def candidates_from_ldconfig() -> list[str]:
    out: list[str] = []
    env = os.environ.copy()
    env["PATH"] = env.get("PATH", "") + ":/usr/sbin:/sbin"
    try:
        proc = subprocess.run(
            ["ldconfig", "-p"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
            timeout=5,
            check=False,
        )
        for line in proc.stdout.splitlines():
            if "libvulkan_radeon.so" in line and "=>" in line:
                out.append(line.split("=>", 1)[1].strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def find_radv(bits: int) -> str:
    env_override = os.environ.get("D500_CF_RADV_PATH", "") if bits == 64 else ""
    fs_64 = [
        "/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so",
        "/usr/lib/aarch64-linux-gnu/libvulkan_radeon.so",
        "/usr/lib/powerpc64le-linux-gnu/libvulkan_radeon.so",
        "/usr/lib/riscv64-linux-gnu/libvulkan_radeon.so",
        "/usr/lib64/libvulkan_radeon.so",
        "/run/opengl-driver/lib/libvulkan_radeon.so",
        "/usr/local/lib64/libvulkan_radeon.so",
        "/usr/local/lib/x86_64-linux-gnu/libvulkan_radeon.so",
        "/usr/local/lib/libvulkan_radeon.so",
        "/usr/lib/libvulkan_radeon.so",
        "/usr/lib/x86_64-linux-gnu/GL/default/lib/libvulkan_radeon.so",
    ]
    fs_32 = [
        "/usr/lib32/libvulkan_radeon.so",
        "/usr/lib/i386-linux-gnu/libvulkan_radeon.so",
        "/usr/lib/i686-linux-gnu/libvulkan_radeon.so",
        "/run/opengl-driver-32/lib/libvulkan_radeon.so",
        "/usr/local/lib32/libvulkan_radeon.so",
        "/usr/lib/libvulkan_radeon.so",
        "/usr/lib/i386-linux-gnu/GL/default/lib/libvulkan_radeon.so",
    ]

    ordered: list[str] = []
    if env_override:
        ordered.append(env_override)
    ordered.extend(candidates_from_manifests())
    ordered.extend(candidates_from_ldconfig())
    ordered.extend(fs_64 if bits == 64 else fs_32)

    seen: set[str] = set()
    for p in ordered:
        if not p or p in seen:
            continue
        seen.add(p)
        if elf_bits(p) == bits:
            return p
    return ""


def write_32bit_manifest(out_paths: list[str]) -> str:
    found = find_radv(32)
    api_ver = "1.3.363"
    for d in ("/run/opengl-driver-32/share/vulkan/icd.d", "/etc/vulkan/icd.d", "/usr/share/vulkan/icd.d"):
        for mf in sorted(glob.glob(os.path.join(d, "*radeon*.json"))):
            try:
                icd = json.load(open(mf, "r", encoding="utf-8")).get("ICD", {})
                lp = icd.get("library_path", "")
                if lp and os.path.isabs(lp) and elf_bits(lp) == 32:
                    api_ver = icd.get("api_version", api_ver)
                    break
            except (OSError, ValueError):
                pass
    # Keep a sensible distro-typical fallback path if 32-bit RADV is not installed yet
    lib_path = found
    if not lib_path:
        if os.path.isdir("/usr/lib/i386-linux-gnu") or os.path.isdir("/usr/lib/x86_64-linux-gnu"):
            lib_path = "/usr/lib/i386-linux-gnu/libvulkan_radeon.so"
        elif os.path.isdir("/run/opengl-driver-32/lib"):
            lib_path = "/run/opengl-driver-32/lib/libvulkan_radeon.so"
        elif os.path.isdir("/usr/lib64") and not os.path.isdir("/usr/lib32"):
            lib_path = "/usr/lib/libvulkan_radeon.so"
        else:
            lib_path = "/usr/lib32/libvulkan_radeon.so"

    payload = {
        "file_format_version": "1.0.1",
        "ICD": {
            "library_path": lib_path,
            "api_version": api_ver,
        },
    }
    txt = json.dumps(payload, indent=4) + "\n"
    for op in out_paths:
        os.makedirs(os.path.dirname(os.path.abspath(op)), exist_ok=True)
        with open(op, "w", encoding="utf-8") as f:
            f.write(txt)
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, choices=(32, 64), default=64)
    ap.add_argument("--write-32", nargs="+", metavar="JSON_OUT")
    args = ap.parse_args()

    if args.write_32:
        write_32bit_manifest(args.write_32)
        return 0

    res = find_radv(args.bits)
    if res:
        print(res)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
