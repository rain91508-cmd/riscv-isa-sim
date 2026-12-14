// spr_directed.c -- SPR group directed tests for the Spike
// model (spr transfer group, tag 0x06; spr push/pop group, tag
// 0x07; descriptor-query group, tag 0x08), after Landing 2 gave
// all three groups execution (docs/LGPU_SPR_RV32_Design.md,
// isa/lgpu_isa.py). Positive cases self-check and return the
// case number on failure (0 = pass); negative cases must trap
// with an illegal instruction (the start.S trap handler exits
// via tohost with code 0xEE = 238), and reaching main's return
// there means NO trap -> failure.
//   CASE 1: spr.st/spr.ld rank-order pairing, mask 0x11 (slots
//           0 and 4 pair with GPR[base+0] and GPR[base+1]).
//   CASE 2: spr.st/spr.ld rank-order pairing, mask 0x84 (slots
//           2 and 7).
//   CASE 3: spr.st.sync bank 0 mask 0 (the pure wait) and
//           spr.ld.sync on an idle bank execute as no-ops.
//   CASE 4: spr.ld bank 3 base 8 mask 0x81 (the 2026-12-08
//           pinning case 2 word, now executing).
//   CASE 5: spr.push bank 17, 2 banks, then spr.pop of the same
//           banks: executes, stack pointer restored.
//   CASE 6: spr.pop bank 30, 2 banks alone: executes (the
//           pointer advances by 64; contents are whatever the
//           stack held).
//   CASE 7: spr.st with a 5-bit mask (popcount > 4) traps.
//   CASE 8: push/pop roundtrip, 1 bank (bank 3): all 8 slots
//           survive a clobber between push and pop; the stack
//           pointer is restored.
//   CASE 9: push/pop roundtrip, 2 banks (banks 17/18).
//   CASE 10: dquery.size / dquery.levels against a programmed
//           2-level descriptor (level 1 = 32x16 of a 64x32
//           image): levels = 2; size at level 1 packs
//           32 | 16<<16 at rd and 1 | 2<<16 at rd+1.
//   CASE 11: tex funct3 7 (the freed SIZE slot) traps.
//   CASE 12: spr.push with aux = 2 (reserved bank count) traps.
// The .word literals are the encoders' outputs verbatim
// (enc_sprx / enc_sprpp / enc_dquery), in the house style of
// the tex and stex directed tests.
#include <stdint.h>
#include <stddef.h>

void* memset(void* d, int v, size_t n) {
  unsigned char* p = d;
  while (n--) *p++ = (unsigned char)v;
  return d;
}
void* memcpy(void* d, const void* s, size_t n) {
  unsigned char* p = d;
  const unsigned char* q = s;
  while (n--) *p++ = (unsigned char)*q++;
  return d;
}

#ifndef CASE
#define CASE 1
#endif

#if CASE == 10
static uint8_t img_tab[2 * 32];
static uint8_t texel[4] = {0, 0, 0, 0};
#endif

int main(void) {
#if CASE == 1
  uint32_t a = 0x11111111u, b = 0x22222222u, r0 = 0, r1 = 0;
  __asm__ volatile(
      "mv a0, %[a]\n\tmv a1, %[b]\n\t"
      ".word 0x0D12852Bu\n\t"  // spr.st bank5 base10 mask 0x11
      "mv a0, zero\n\tmv a1, zero\n\t"
      "mv s4, zero\n\tmv s5, zero\n\t"
      ".word 0x4D128A2Bu\n\t"  // spr.ld bank5 base20 mask 0x11
      "mv %[r0], s4\n\tmv %[r1], s5\n\t"
      : [r0] "=r"(r0), [r1] "=r"(r1)
      : [a] "r"(a), [b] "r"(b)
      : "a0", "a1", "s4", "s5", "memory");
  return (r0 == a && r1 == b) ? 0 : 1;
#elif CASE == 2
  uint32_t a = 0x33333333u, b = 0x44444444u, r0 = 0, r1 = 0;
  __asm__ volatile(
      "mv a0, %[a]\n\tmv a1, %[b]\n\t"
      ".word 0x0C42C52Bu\n\t"  // spr.st bank5 base10 mask 0x84
      "mv a0, zero\n\tmv a1, zero\n\t"
      "mv s4, zero\n\tmv s5, zero\n\t"
      ".word 0x4C42CA2Bu\n\t"  // spr.ld bank5 base20 mask 0x84
      "mv %[r0], s4\n\tmv %[r1], s5\n\t"
      : [r0] "=r"(r0), [r1] "=r"(r1)
      : [a] "r"(a), [b] "r"(b)
      : "a0", "a1", "s4", "s5", "memory");
  return (r0 == a && r1 == b) ? 0 : 2;
#elif CASE == 3
  __asm__ volatile(
      ".word 0x8C00002Bu\n\t"  // spr.st.sync bank0 base0 mask 0x00
      ".word 0xCCFF8E2Bu\n\t"  // spr.ld.sync bank31 base28 mask 0x0F
      ::: "memory");
  return 0;  // reaching here is the pass: both waits were no-ops
#elif CASE == 4
  uint32_t a = 0x55555555u, b = 0x66666666u, r0 = 0, r1 = 0;
  __asm__ volatile(
      "mv s0, %[a]\n\tmv s1, %[b]\n\t"
      ".word 0x0C11C42Bu\n\t"  // spr.st bank3 base8 mask 0x81
      "mv s0, zero\n\tmv s1, zero\n\t"
      ".word 0x4C11C42Bu\n\t"  // spr.ld bank3 base8 mask 0x81
      "mv %[r0], s0\n\tmv %[r1], s1\n\t"
      : [r0] "=r"(r0), [r1] "=r"(r1)
      : [a] "r"(a), [b] "r"(b)
      : "s0", "s1", "memory");
  return (r0 == a && r1 == b) ? 0 : 4;
#elif CASE == 5
  uint32_t sp0, sp1;
  __asm__ volatile("mv %0, sp" : "=r"(sp0));
  __asm__ volatile(
      ".word 0x4E08802Bu\n\t"  // spr.push bank17, 2 banks
      ".word 0x4E08902Bu\n\t"  // spr.pop  bank17, 2 banks
      ::: "memory");
  __asm__ volatile("mv %0, sp" : "=r"(sp1));
  return sp0 == sp1 ? 0 : 5;
#elif CASE == 6
  uint32_t sp0, sp1;
  __asm__ volatile("mv %0, sp" : "=r"(sp0));
  __asm__ volatile(
      ".word 0x4E0F102Bu\n\t"  // spr.pop bank30, 2 banks
      ::: "memory");
  __asm__ volatile("mv %0, sp" : "=r"(sp1));
  return sp1 == sp0 + 64 ? 0 : 6;
#elif CASE == 7
  __asm__ volatile(
      ".word 0x0DF0002Bu\n\t"  // spr.st bank0 base0 mask 0x1F (5 bits)
      ::: "memory");
  return 0;  // only reached if no trap fired
#elif CASE == 8
  uint32_t pat[8], out[8];
  uint32_t sp0, sp1;
  for (int i = 0; i < 8; i++) pat[i] = 0xA5000000u + (uint32_t)i;
  __asm__ volatile("mv %0, sp" : "=r"(sp0));
  __asm__ volatile(
      "mv a0, %[p0]\n\tmv a1, %[p1]\n\tmv a2, %[p2]\n\tmv a3, %[p3]\n\t"
      ".word 0x0CF1852Bu\n\t"  // spr.st bank3 base10 mask 0x0F
      "mv a4, %[p4]\n\tmv a5, %[p5]\n\tmv a6, %[p6]\n\tmv a7, %[p7]\n\t"
      ".word 0x0D01F72Bu\n\t"  // spr.st bank3 base14 mask 0xF0
      ".word 0x0E01802Bu\n\t"  // spr.push bank3
      // clobber the bank with zeros
      "mv a0, zero\n\tmv a1, zero\n\tmv a2, zero\n\tmv a3, zero\n\t"
      ".word 0x0CF1852Bu\n\t"
      "mv a4, zero\n\tmv a5, zero\n\tmv a6, zero\n\tmv a7, zero\n\t"
      ".word 0x0D01F72Bu\n\t"
      ".word 0x0E01902Bu\n\t"  // spr.pop bank3
      ".word 0x4CF18A2Bu\n\t"  // spr.ld bank3 base20 mask 0x0F
      ".word 0x4D01FC2Bu\n\t"  // spr.ld bank3 base24 mask 0xF0
      "mv %[o0], s4\n\tmv %[o1], s5\n\tmv %[o2], s6\n\tmv %[o3], s7\n\t"
      "mv %[o4], s8\n\tmv %[o5], s9\n\tmv %[o6], s10\n\tmv %[o7], s11\n\t"
      : [o0] "=r"(out[0]), [o1] "=r"(out[1]), [o2] "=r"(out[2]),
        [o3] "=r"(out[3]), [o4] "=r"(out[4]), [o5] "=r"(out[5]),
        [o6] "=r"(out[6]), [o7] "=r"(out[7])
      : [p0] "r"(pat[0]), [p1] "r"(pat[1]), [p2] "r"(pat[2]),
        [p3] "r"(pat[3]), [p4] "r"(pat[4]), [p5] "r"(pat[5]),
        [p6] "r"(pat[6]), [p7] "r"(pat[7])
      : "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7",
        "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "memory");
  __asm__ volatile("mv %0, sp" : "=r"(sp1));
  if (sp0 != sp1) return 8;
  for (int i = 0; i < 8; i++)
    if (out[i] != pat[i]) return 8;
  return 0;
#elif CASE == 9
  uint32_t pat[16], out[16];
  uint32_t sp0, sp1;
  for (int i = 0; i < 16; i++) pat[i] = 0xB6000000u + (uint32_t)i;
  __asm__ volatile("mv %0, sp" : "=r"(sp0));
  __asm__ volatile(
      "mv a0, %[p0]\n\tmv a1, %[p1]\n\tmv a2, %[p2]\n\tmv a3, %[p3]\n\t"
      ".word 0x0CF8852Bu\n\t"  // spr.st bank17 base10 mask 0x0F
      "mv a4, %[p4]\n\tmv a5, %[p5]\n\tmv a6, %[p6]\n\tmv a7, %[p7]\n\t"
      ".word 0x0D08F72Bu\n\t"  // spr.st bank17 base14 mask 0xF0
      "mv a0, %[p8]\n\tmv a1, %[p9]\n\tmv a2, %[p10]\n\tmv a3, %[p11]\n\t"
      ".word 0x0CF9052Bu\n\t"  // spr.st bank18 base10 mask 0x0F
      "mv a4, %[p12]\n\tmv a5, %[p13]\n\tmv a6, %[p14]\n\tmv a7, %[p15]\n\t"
      ".word 0x0D09772Bu\n\t"  // spr.st bank18 base14 mask 0xF0
      ".word 0x4E08802Bu\n\t"  // spr.push bank17, 2 banks
      // clobber both banks with zeros
      "mv a0, zero\n\tmv a1, zero\n\tmv a2, zero\n\tmv a3, zero\n\t"
      ".word 0x0CF8852Bu\n\t"
      "mv a4, zero\n\tmv a5, zero\n\tmv a6, zero\n\tmv a7, zero\n\t"
      ".word 0x0D08F72Bu\n\t"
      "mv a0, zero\n\tmv a1, zero\n\tmv a2, zero\n\tmv a3, zero\n\t"
      ".word 0x0CF9052Bu\n\t"
      "mv a4, zero\n\tmv a5, zero\n\tmv a6, zero\n\tmv a7, zero\n\t"
      ".word 0x0D09772Bu\n\t"
      ".word 0x4E08902Bu\n\t"  // spr.pop bank17, 2 banks
      :
      : [p0] "r"(pat[0]), [p1] "r"(pat[1]), [p2] "r"(pat[2]),
        [p3] "r"(pat[3]), [p4] "r"(pat[4]), [p5] "r"(pat[5]),
        [p6] "r"(pat[6]), [p7] "r"(pat[7]), [p8] "r"(pat[8]),
        [p9] "r"(pat[9]), [p10] "r"(pat[10]), [p11] "r"(pat[11]),
        [p12] "r"(pat[12]), [p13] "r"(pat[13]), [p14] "r"(pat[14]),
        [p15] "r"(pat[15])
      : "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "memory");
  __asm__ volatile(
      ".word 0x4CF88A2Bu\n\t"  // spr.ld bank17 base20 mask 0x0F
      ".word 0x4D08FC2Bu\n\t"  // spr.ld bank17 base24 mask 0xF0
      "mv %[o0], s4\n\tmv %[o1], s5\n\tmv %[o2], s6\n\tmv %[o3], s7\n\t"
      "mv %[o4], s8\n\tmv %[o5], s9\n\tmv %[o6], s10\n\tmv %[o7], s11\n\t"
      ".word 0x4CF90A2Bu\n\t"  // spr.ld bank18 base20 mask 0x0F
      ".word 0x4D097C2Bu\n\t"  // spr.ld bank18 base24 mask 0xF0
      "mv %[o8], s4\n\tmv %[o9], s5\n\tmv %[o10], s6\n\tmv %[o11], s7\n\t"
      "mv %[o12], s8\n\tmv %[o13], s9\n\tmv %[o14], s10\n\tmv %[o15], s11\n\t"
      : [o0] "=r"(out[0]), [o1] "=r"(out[1]), [o2] "=r"(out[2]),
        [o3] "=r"(out[3]), [o4] "=r"(out[4]), [o5] "=r"(out[5]),
        [o6] "=r"(out[6]), [o7] "=r"(out[7]), [o8] "=r"(out[8]),
        [o9] "=r"(out[9]), [o10] "=r"(out[10]), [o11] "=r"(out[11]),
        [o12] "=r"(out[12]), [o13] "=r"(out[13]),
        [o14] "=r"(out[14]), [o15] "=r"(out[15])
      :
      : "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "memory");
  __asm__ volatile("mv %0, sp" : "=r"(sp1));
  if (sp0 != sp1) return 9;
  for (int i = 0; i < 16; i++)
    if (out[i] != pat[i]) return 9;
  return 0;
#elif CASE == 10
  // Two-level descriptor: level 0 is 64x32, level 1 is 32x16,
  // depth 1, levels 2 in every entry.
  for (int l = 0; l < 2; l++) {
    uint8_t* d = img_tab + l * 32;
    uint64_t base = (uint64_t)(uintptr_t)texel;
    uint32_t dim = l == 0 ? 64 : 32;
    memcpy(d + 0, &base, 8);
    uint32_t rs = dim * 4, is = dim * dim * 4, w = dim, h = dim / 2,
             dep = 1;
    memcpy(d + 8, &rs, 4);
    memcpy(d + 12, &is, 4);
    memcpy(d + 16, &w, 4);
    memcpy(d + 20, &h, 4);
    memcpy(d + 24, &dep, 4);
    d[28] = 1;  // format R8G8B8A8_UNORM
    d[29] = 2;  // target 2D
    d[30] = 0;  // tiling linear
    d[31] = 2;  // levels
  }
  __asm__ volatile("csrw 0x8f1, %0" ::"r"((uint64_t)(uintptr_t)img_tab));
  __asm__ volatile("csrw 0x8f2, %0" ::"r"((uint64_t)sizeof(img_tab)));
  uint32_t lv = 0, lo = 0, hi = 0;
  __asm__ volatile(
      "mv t1, zero\n\t"        // x6: image handle 0
      "mv t3, zero\n\t"        // x28: lod operand 0 (for levels)
      ".word 0x11C31F2Bu\n\t"  // dquery.levels rd=30 rs1=t1 rs2=t3
      "mv %[lv], t5\n\t"
      "li t3, 1\n\t"           // lod operand 1 (level 1)
      ".word 0x11C30F2Bu\n\t"  // dquery.size rd=30 rs1=t1 rs2=t3
      "mv %[lo], t5\n\tmv %[hi], t6\n\t"
      : [lv] "=r"(lv), [lo] "=r"(lo), [hi] "=r"(hi)
      :
      : "t1", "t3", "t5", "t6", "memory");
  if (lv != 2) return 10;
  if (lo != (32u | (16u << 16))) return 10;
  if (hi != (1u | (2u << 16))) return 10;
  return 0;
#elif CASE == 11
  __asm__ volatile(
      ".word 0x0605712Bu\n\t"  // tex funct3=7 (freed SIZE slot)
      ::: "memory");
  return 0;  // only reached if no trap fired
#else  // CASE == 12
  __asm__ volatile(
      ".word 0x8E02802Bu\n\t"  // spr.push bank5 aux=2 (reserved)
      ::: "memory");
  return 0;  // only reached if no trap fired
#endif
}
