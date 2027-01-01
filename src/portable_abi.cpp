// Portable ABI shims enabled under -DCF_PORTABLE_BINARY=ON (-Wl,--wrap=...).
// Prevents newer builder toolchains' static libstdc++.a / libgcc.a archives
// from pulling in GLIBC_2.36 (arc4random) or GLIBC_2.38 (__isoc23_strtoul),
// keeping prebuilt binaries compatible back to GLIBC 2.35 (Ubuntu 22.04 LTS,
// Debian 12, Steam Linux Runtime sniper, Fedora, openSUSE, Arch, Void, etc.).

#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <unistd.h>

extern "C" {

__attribute__((visibility("hidden")))
uint32_t __wrap_arc4random(void) {
    uint32_t v = 0;
    if (getentropy(&v, sizeof(v)) == 0) {
        return v;
    }
    // Fallback mixer if getentropy ever fails under restricted seccomp
    static uint64_t state = 0x9e3779b97f4a7c15ULL;
    uint64_t x = __atomic_add_fetch(&state, 0x9e3779b97f4a7c15ULL ^ (uintptr_t)&v, __ATOMIC_RELAXED);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return (uint32_t)(x ^ (x >> 31));
}

__attribute__((visibility("hidden")))
unsigned long __wrap___isoc23_strtoul(const char* nptr, char** endptr, int base) {
    if (!nptr) {
        if (endptr) *endptr = nullptr;
        return 0;
    }
    const char* s = nptr;
    while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r' || *s == '\f' || *s == '\v') {
        ++s;
    }
    bool neg = false;
    if (*s == '-' || *s == '+') {
        neg = (*s == '-');
        ++s;
    }
    if ((base == 0 || base == 16) && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        const char c2 = s[2];
        if ((c2 >= '0' && c2 <= '9') || (c2 >= 'a' && c2 <= 'f') || (c2 >= 'A' && c2 <= 'F')) {
            base = 16;
            s += 2;
        }
    } else if ((base == 0 || base == 2) && s[0] == '0' && (s[1] == 'b' || s[1] == 'B')) {
        if (s[2] == '0' || s[2] == '1') {
            base = 2;
            s += 2;
        }
    }
    if (base == 0) {
        base = (*s == '0') ? 8 : 10;
    }
    if (base < 2 || base > 36) {
        errno = EINVAL;
        if (endptr) *endptr = const_cast<char*>(nptr);
        return 0;
    }

    const unsigned long cutoff = ULONG_MAX / (unsigned long)base;
    const unsigned long cutlim = ULONG_MAX % (unsigned long)base;
    unsigned long acc = 0;
    bool any = false;
    bool overflow = false;

    for (;; ++s) {
        unsigned char c = (unsigned char)*s;
        int digit = -1;
        if (c >= '0' && c <= '9') digit = c - '0';
        else if (c >= 'a' && c <= 'z') digit = c - 'a' + 10;
        else if (c >= 'A' && c <= 'Z') digit = c - 'A' + 10;
        if (digit < 0 || digit >= base) break;

        any = true;
        if (overflow || acc > cutoff || (acc == cutoff && (unsigned long)digit > cutlim)) {
            overflow = true;
        } else {
            acc = acc * (unsigned long)base + (unsigned long)digit;
        }
    }

    if (endptr) {
        *endptr = const_cast<char*>(any ? s : nptr);
    }
    if (overflow) {
        errno = ERANGE;
        return ULONG_MAX;
    }
    return neg ? (0UL - acc) : acc;
}

} // extern "C"
