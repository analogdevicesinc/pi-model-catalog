/* memcpy, memmove and memset for the Cortex-M55, displacing newlib-nano's.
 *
 * The image links --specs=nano.specs, and newlib-nano builds its string
 * functions for size: the memcpy it links (libc_a-memcpy-stub.o, 26 B of code) and its memmove
 * and memset are byte-at-a-time C loops. MEASURED on silicon with E_ENC_T_*: one 10 s
 * encoder window spent 313 ms copying graph inputs into the Vela arena, 133 ms in wh_requant()'s
 * identity copies and 64 ms copying outputs back into X, about 44 MB at roughly 110 MB/s, which is
 * a third of a byte per cycle. Strong definitions here displace the archive's, because a symbol
 * already defined by an object is never pulled from a library.
 *
 * Written as words, and GCC vectorises them. At -O2 the aligned and unaligned word loops become
 * Helium VLDRW/VLDRB and VSTRW. That is safe here because the pack's SystemInit() sets CPACR's
 * CP10 and CP11 before anything in the C library runs, and an interrupt handler that copies (the
 * PDM handler's PCM push) gets the FP context lazily stacked like any other. Loads may be
 * unaligned; stores are aligned first.
 *
 * GCC recognises a copy loop and turns it into a call to memcpy, which inside memcpy is infinite
 * recursion. no-tree-loop-distribute-patterns stops that, for this file only.
 */
#include <stddef.h>
#include <stdint.h>

#pragma GCC optimize ("no-tree-loop-distribute-patterns")

typedef uint32_t __attribute__((may_alias, aligned(1))) u32u;   /* unaligned, any object */
typedef uint32_t __attribute__((may_alias)) u32a;                /* aligned, any object   */

static inline void copy_fwd(uint8_t *d, const uint8_t *s, size_t n)
{
    while (n && ((uintptr_t)d & 3u)) { *d++ = *s++; n--; }
    if (((uintptr_t)s & 3u) == 0u) {
        u32a *dw = (u32a *)(void *)d;
        const u32a *sw = (const u32a *)(const void *)s;
        while (n >= 32u) {
            uint32_t a = sw[0], b = sw[1], c = sw[2], e = sw[3];
            uint32_t f = sw[4], g = sw[5], h = sw[6], i = sw[7];
            dw[0] = a; dw[1] = b; dw[2] = c; dw[3] = e;
            dw[4] = f; dw[5] = g; dw[6] = h; dw[7] = i;
            sw += 8; dw += 8; n -= 32u;
        }
        while (n >= 4u) { *dw++ = *sw++; n -= 4u; }
        d = (uint8_t *)(void *)dw;
        s = (const uint8_t *)(const void *)sw;
    } else {
        u32a *dw = (u32a *)(void *)d;
        while (n >= 16u) {
            uint32_t a = *(const u32u *)(const void *)(s + 0);
            uint32_t b = *(const u32u *)(const void *)(s + 4);
            uint32_t c = *(const u32u *)(const void *)(s + 8);
            uint32_t e = *(const u32u *)(const void *)(s + 12);
            dw[0] = a; dw[1] = b; dw[2] = c; dw[3] = e;
            dw += 4; s += 16; n -= 16u;
        }
        while (n >= 4u) { *dw++ = *(const u32u *)(const void *)s; s += 4; n -= 4u; }
        d = (uint8_t *)(void *)dw;
    }
    while (n--) *d++ = *s++;
}

/* Highest address first, for a destination that overlaps the source from above. */
static inline void copy_bwd(uint8_t *d, const uint8_t *s, size_t n)
{
    d += n; s += n;
    while (n && ((uintptr_t)d & 3u)) { *--d = *--s; n--; }
    u32a *dw = (u32a *)(void *)d;
    while (n >= 16u) {
        s -= 16;
        uint32_t a = *(const u32u *)(const void *)(s + 0);
        uint32_t b = *(const u32u *)(const void *)(s + 4);
        uint32_t c = *(const u32u *)(const void *)(s + 8);
        uint32_t e = *(const u32u *)(const void *)(s + 12);
        dw -= 4;
        dw[3] = e; dw[2] = c; dw[1] = b; dw[0] = a;
        n -= 16u;
    }
    d = (uint8_t *)(void *)dw;
    while (n--) *--d = *--s;
}

void *memcpy(void *restrict dst, const void *restrict src, size_t n)
{
    copy_fwd((uint8_t *)dst, (const uint8_t *)src, n);
    return dst;
}

/* A forward copy is safe whenever the destination starts below the source: every word is loaded
 * before the store that could overwrite it, because the stores trail the loads. */
void *memmove(void *dst, const void *src, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if (d == s || n == 0u) return dst;
    if (d < s || d >= s + n) copy_fwd(d, s, n);
    else                     copy_bwd(d, s, n);
    return dst;
}

void *memset(void *dst, int c, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    const uint8_t b = (uint8_t)c;
    while (n && ((uintptr_t)d & 3u)) { *d++ = b; n--; }
    const uint32_t w = 0x01010101u * b;
    u32a *dw = (u32a *)(void *)d;
    while (n >= 16u) { dw[0] = w; dw[1] = w; dw[2] = w; dw[3] = w; dw += 4; n -= 16u; }
    while (n >= 4u) { *dw++ = w; n -= 4u; }
    d = (uint8_t *)(void *)dw;
    while (n--) *d++ = b;
    return dst;
}
