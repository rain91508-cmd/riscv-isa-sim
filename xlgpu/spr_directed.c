// spr_directed.c -- SPR group directed tests for the Spike
// model (spr window switch group, tag 0x06; spr push/pop
// group, tag 0x07; descriptor-query group, tag 0x08), after
// Landing 3 replaced the Landing-2 transfer group with the
// bank-mapping window (docs/LGPU_SPR_RV32_Design.md section
// 1.2 as amended; isa/lgpu_isa.py). Positive cases self-check
// and return the case number on failure (0 = pass); negative
// cases must trap with an illegal instruction (the start.S
// trap handler exits via tohost with code 0xEE = 238), and
// reaching main's return there means NO trap -> failure.
//
//   CASE 1: home aliasing at the reset mapping: values in
//           x8..x15 ARE bank 0's slots -- spr.push b0 /
//           spr.pop b0 roundtrips them, stack pointer restored.
//   CASE 2: switch roundtrip: bank 0 values survive a switch
//           to base 3 and back; bank 3 starts zeroed, takes
//           window writes, and reads them back after a second
//           switch.
//   CASE 3: CSR lgpu.sprmap readback (0 at reset, follows the
//           switch) and the pure-wait form: spr.map.sync at the
//           current base executes as a no-op wait.
//   CASE 4: maximum base 29: banks 29 and 31 take window
//           writes; home banks are untouched.
//   CASE 5: spr.push/spr.pop of banks 17/18 execute, stack
//           pointer restored (Landing 2 case, unchanged).
//   CASE 6: spr.pop bank 30, 2 banks alone: executes (the
//           pointer advances by 64) (Landing 2 case, unchanged).
//   CASE 7: spr.map with base 30 traps (out-of-range base).
//   CASE 8: push/pop roundtrip staged through the window,
//           bank 3: all 8 slots survive a window clobber
//           between push and pop; stack pointer restored.
//   CASE 9: push/pop roundtrip staged through the window,
//           banks 17/18 at base 17 (16 slots).
//   CASE 10: dquery.size / dquery.levels against a programmed
//           2-level descriptor (Landing 2 case, unchanged).
//   CASE 11: tex funct3 7 (the freed SIZE slot) traps
//           (Landing 2 case, unchanged).
//   CASE 12: spr.push with aux = 2 (reserved bank count)
//           traps (Landing 2 case, unchanged).
//   CASE 13: a Zicsr write to lgpu.sprmap does not move the
//           mapping (the CSR is read-only; the mapping
//           changes only via spr.map). Spike drops the write
//           like every Xlgpu CSR write in this Spike version;
//           the interpreters fault it.
//   CASE 14: dquery.samples executes and returns the
//           descriptor record's sample count (grill item 4,
//           ruled 2026-12-14, folded into Landing 3).
//   CASE 15: push/pop of a MAPPED bank from a DIFFERENT
//           mapping (the storage invariant): bank 3 is pushed
//           while mapped at base 3, bank 0 is written at base
//           0, bank 3 is popped while mapped at base 0, and
//           both banks read back intact under their own
//           mappings.
//   CASE 16: tex interleave (the storage invariant at the
//           texture unit): u/v staged into bank 3 through the
//           window, tex.sample reads bank 3 and writes bank
//           5, and the results are read from the window
//           (bank 5 is the third window bank at base 3)
//           without another switch.
//
// The .word literals are the encoders' outputs verbatim
// (enc_sprmap / enc_sprpp / enc_dquery / enc_tex), in the
// house style of the tex and stex directed tests. Asm blocks
// that contain a switch list every window register as a
// clobber and move data through memory via a pointer
// normalized into t0 first: a switch rewrites x8..x31, so no
// C value may sit in a window register across one -- the
// same discipline the translator's staging blocks follow.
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

#if CASE == 10 || CASE == 14
static uint8_t img_tab[2 * 32];
static uint8_t texel[4] = {0, 0, 0, 0};
#endif

#if CASE == 16
static uint8_t img_tab[32];
static uint8_t samp_tab[16];
static uint8_t texels[4 * 4 * 4];
#endif

// Window clobber set for blocks containing a switch.
#define WINCL "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", \
              "s8", "s9", "s10", "s11", "a0", "a1", "a2", "a3", \
              "a4", "a5", "a6", "a7", "t3", "t4", "t5", "t6"

int main(void) {
#if CASE == 1
  static uint32_t io[8];
  uint32_t sp0, sp1;
  for (int i = 0; i < 8; i++) io[i] = 0x11000000u + (uint32_t)i;
  __asm__ volatile("mv %0, sp" : "=r"(sp0));
  __asm__ volatile(
      "mv t0, %[p]\n\t"
      "lw s0, 0(t0)\n\tlw s1, 4(t0)\n\tlw a0, 8(t0)\n\tlw a1, 12(t0)\n\t"
      "lw a2, 16(t0)\n\tlw a3, 20(t0)\n\tlw a4, 24(t0)\n\tlw a5, 28(t0)\n\t"
      ".word 0x0E00002Bu\n\t"  // spr.push b0, 1 bank
      "mv s0, zero\n\tmv s1, zero\n\tmv a0, zero\n\tmv a1, zero\n\t"
      "mv a2, zero\n\tmv a3, zero\n\tmv a4, zero\n\tmv a5, zero\n\t"
      ".word 0x0E00102Bu\n\t"  // spr.pop b0, 1 bank
      "sw s0, 0(t0)\n\tsw s1, 4(t0)\n\tsw a0, 8(t0)\n\tsw a1, 12(t0)\n\t"
      "sw a2, 16(t0)\n\tsw a3, 20(t0)\n\tsw a4, 24(t0)\n\tsw a5, 28(t0)\n\t"
      :
      : [p] "r"(io)
      : WINCL, "t0", "memory");
  __asm__ volatile("mv %0, sp" : "=r"(sp1));
  if (sp0 != sp1) return 1;
  for (int i = 0; i < 8; i++)
    if (io[i] != 0x11000000u + (uint32_t)i) return 1;
  return 0;
#elif CASE == 2
  static uint32_t io[24];
  for (int i = 0; i < 8; i++) {
    io[i] = 0x22000000u + (uint32_t)i;       // A: bank 0 pattern
    io[8 + i] = 0x33000000u + (uint32_t)i;   // B: bank 3 pattern
  }
  __asm__ volatile(
      "mv t0, %[p]\n\t"
      // bank 0 <- A (reset mapping)
      "lw s0, 0(t0)\n\tlw s1, 4(t0)\n\tlw a0, 8(t0)\n\tlw a1, 12(t0)\n\t"
      "lw a2, 16(t0)\n\tlw a3, 20(t0)\n\tlw a4, 24(t0)\n\tlw a5, 28(t0)\n\t"
      ".word 0x0C01802Bu\n\t"  // spr.map b3
      // bank 3's current contents (expect zeros) -> io[16..23]
      "sw s0, 64(t0)\n\tsw s1, 68(t0)\n\tsw a0, 72(t0)\n\tsw a1, 76(t0)\n\t"
      "sw a2, 80(t0)\n\tsw a3, 84(t0)\n\tsw a4, 88(t0)\n\tsw a5, 92(t0)\n\t"
      // bank 3 <- B
      "lw s0, 32(t0)\n\tlw s1, 36(t0)\n\tlw a0, 40(t0)\n\tlw a1, 44(t0)\n\t"
      "lw a2, 48(t0)\n\tlw a3, 52(t0)\n\tlw a4, 56(t0)\n\tlw a5, 60(t0)\n\t"
      ".word 0x0C00002Bu\n\t"  // spr.map b0
      // bank 0 again (expect A) -> io[0..7]
      "sw s0, 0(t0)\n\tsw s1, 4(t0)\n\tsw a0, 8(t0)\n\tsw a1, 12(t0)\n\t"
      "sw a2, 16(t0)\n\tsw a3, 20(t0)\n\tsw a4, 24(t0)\n\tsw a5, 28(t0)\n\t"
      ".word 0x0C01802Bu\n\t"  // spr.map b3
      // bank 3 again (expect B) -> io[8..15]
      "sw s0, 32(t0)\n\tsw s1, 36(t0)\n\tsw a0, 40(t0)\n\tsw a1, 44(t0)\n\t"
      "sw a2, 48(t0)\n\tsw a3, 52(t0)\n\tsw a4, 56(t0)\n\tsw a5, 60(t0)\n\t"
      ".word 0x0C00002Bu\n\t"  // spr.map b0
      :
      : [p] "r"(io)
      : WINCL, "t0", "memory");
  for (int i = 0; i < 8; i++) {
    if (io[i] != 0x22000000u + (uint32_t)i) return 2;
    if (io[8 + i] != 0x33000000u + (uint32_t)i) return 2;
    if (io[16 + i] != 0) return 2;
  }
  return 0;
#elif CASE == 3
  uint32_t v0, v1, v2, v3, v4;
  // The switch blocks carry the full window clobber set: a
  // switch rewrites x8..x31, so the csrr results must not be
  // kept in window registers across one.
  __asm__ volatile("csrr %0, 0x8da" : "=r"(v0));
  __asm__ volatile(".word 0x4C00002B" ::: WINCL, "memory");  // spr.map.sync b0
  __asm__ volatile("csrr %0, 0x8da" : "=r"(v1));
  __asm__ volatile(".word 0x0C02802B" ::: WINCL, "memory");  // spr.map b5
  __asm__ volatile("csrr %0, 0x8da" : "=r"(v2));
  __asm__ volatile(".word 0x4C02802B" ::: WINCL, "memory");  // spr.map.sync b5
  __asm__ volatile("csrr %0, 0x8da" : "=r"(v3));
  __asm__ volatile(".word 0x4C00002B" ::: WINCL, "memory");  // spr.map.sync b0
  __asm__ volatile("csrr %0, 0x8da" : "=r"(v4));
  return (v0 == 0 && v1 == 0 && v2 == 5 && v3 == 5 && v4 == 0) ? 0 : 3;
#elif CASE == 4
  static uint32_t io[32];
  for (int i = 0; i < 8; i++) {
    io[i] = 0x44000000u + (uint32_t)i;       // D: bank 29 pattern
    io[8 + i] = 0x45000000u + (uint32_t)i;   // C: bank 31 pattern
  }
  // Home-bank check is snapshot-based: at base 0 the window
  // shows the machine's live registers (the C code's own
  // state), not zeros -- the excursion must preserve them.
  __asm__ volatile(
      "mv t0, %[p]\n\t"
      // snapshot of bank 0 (live registers) -> io[24..31]
      "sw s0, 96(t0)\n\tsw s1, 100(t0)\n\tsw a0, 104(t0)\n\tsw a1, 108(t0)\n\t"
      "sw a2, 112(t0)\n\tsw a3, 116(t0)\n\tsw a4, 120(t0)\n\tsw a5, 124(t0)\n\t"
      ".word 0x0C0E802Bu\n\t"  // spr.map b29
      // bank 29 <- D (x8..x15), bank 31 <- C (x24..x31)
      "lw s0, 0(t0)\n\tlw s1, 4(t0)\n\tlw a0, 8(t0)\n\tlw a1, 12(t0)\n\t"
      "lw a2, 16(t0)\n\tlw a3, 20(t0)\n\tlw a4, 24(t0)\n\tlw a5, 28(t0)\n\t"
      "lw s8, 32(t0)\n\tlw s9, 36(t0)\n\tlw s10, 40(t0)\n\tlw s11, 44(t0)\n\t"
      "lw t3, 48(t0)\n\tlw t4, 52(t0)\n\tlw t5, 56(t0)\n\tlw t6, 60(t0)\n\t"
      ".word 0x0C00002Bu\n\t"  // spr.map b0
      // home bank 0 again (expect the snapshot) -> io[16..23]
      "sw s0, 64(t0)\n\tsw s1, 68(t0)\n\tsw a0, 72(t0)\n\tsw a1, 76(t0)\n\t"
      "sw a2, 80(t0)\n\tsw a3, 84(t0)\n\tsw a4, 88(t0)\n\tsw a5, 92(t0)\n\t"
      ".word 0x0C0E802Bu\n\t"  // spr.map b29
      // read back D and C over io[0..15]
      "sw s0, 0(t0)\n\tsw s1, 4(t0)\n\tsw a0, 8(t0)\n\tsw a1, 12(t0)\n\t"
      "sw a2, 16(t0)\n\tsw a3, 20(t0)\n\tsw a4, 24(t0)\n\tsw a5, 28(t0)\n\t"
      "sw s8, 32(t0)\n\tsw s9, 36(t0)\n\tsw s10, 40(t0)\n\tsw s11, 44(t0)\n\t"
      "sw t3, 48(t0)\n\tsw t4, 52(t0)\n\tsw t5, 56(t0)\n\tsw t6, 60(t0)\n\t"
      ".word 0x0C00002Bu\n\t"  // spr.map b0
      :
      : [p] "r"(io)
      : WINCL, "t0", "memory");
  for (int i = 0; i < 8; i++) {
    if (io[i] != 0x44000000u + (uint32_t)i) return 4;
    if (io[8 + i] != 0x45000000u + (uint32_t)i) return 4;
    if (io[16 + i] != io[24 + i]) return 4;
  }
  return 0;
#elif CASE == 5
  uint32_t sp0, sp1;
  __asm__ volatile("mv %0, sp" : "=r"(sp0));
  __asm__ volatile(
      ".word 0x4E08802Bu\n\t"  // spr.push bank17, 2 banks
      ".word 0x4E08902Bu\n\t"  // spr.pop  bank17, 2 banks
      ::: WINCL, "memory");
  __asm__ volatile("mv %0, sp" : "=r"(sp1));
  return sp0 == sp1 ? 0 : 5;
#elif CASE == 6
  uint32_t sp0, sp1;
  __asm__ volatile("mv %0, sp" : "=r"(sp0));
  __asm__ volatile(
      ".word 0x4E0F102Bu\n\t"  // spr.pop bank30, 2 banks
      ::: WINCL, "memory");
  __asm__ volatile("mv %0, sp" : "=r"(sp1));
  return sp1 == sp0 + 64 ? 0 : 6;
#elif CASE == 7
  __asm__ volatile(
      ".word 0x0C0F002Bu\n\t"  // spr.map b30 (out of range)
      ::: "memory");
  return 0;  // only reached if no trap fired
#elif CASE == 8
  static uint32_t io[8];
  uint32_t sp0, sp1;
  for (int i = 0; i < 8; i++) io[i] = 0xA5000000u + (uint32_t)i;
  __asm__ volatile("mv %0, sp" : "=r"(sp0));
  __asm__ volatile(
      "mv t0, %[p]\n\t"
      ".word 0x0C01802Bu\n\t"  // spr.map b3
      "lw s0, 0(t0)\n\tlw s1, 4(t0)\n\tlw a0, 8(t0)\n\tlw a1, 12(t0)\n\t"
      "lw a2, 16(t0)\n\tlw a3, 20(t0)\n\tlw a4, 24(t0)\n\tlw a5, 28(t0)\n\t"
      ".word 0x0E01802Bu\n\t"  // spr.push b3
      "mv s0, zero\n\tmv s1, zero\n\tmv a0, zero\n\tmv a1, zero\n\t"
      "mv a2, zero\n\tmv a3, zero\n\tmv a4, zero\n\tmv a5, zero\n\t"
      ".word 0x0E01902Bu\n\t"  // spr.pop b3
      "sw s0, 0(t0)\n\tsw s1, 4(t0)\n\tsw a0, 8(t0)\n\tsw a1, 12(t0)\n\t"
      "sw a2, 16(t0)\n\tsw a3, 20(t0)\n\tsw a4, 24(t0)\n\tsw a5, 28(t0)\n\t"
      ".word 0x0C00002Bu\n\t"  // spr.map b0
      :
      : [p] "r"(io)
      : WINCL, "t0", "memory");
  __asm__ volatile("mv %0, sp" : "=r"(sp1));
  if (sp0 != sp1) return 8;
  for (int i = 0; i < 8; i++)
    if (io[i] != 0xA5000000u + (uint32_t)i) return 8;
  return 0;
#elif CASE == 9
  static uint32_t io[16];
  uint32_t sp0, sp1;
  for (int i = 0; i < 16; i++) io[i] = 0xB6000000u + (uint32_t)i;
  __asm__ volatile("mv %0, sp" : "=r"(sp0));
  __asm__ volatile(
      "mv t0, %[p]\n\t"
      ".word 0x0C08802Bu\n\t"  // spr.map b17
      // bank 17 <- io[0..7] (x8..x15), bank 18 <- io[8..15] (x16..x23)
      "lw s0, 0(t0)\n\tlw s1, 4(t0)\n\tlw a0, 8(t0)\n\tlw a1, 12(t0)\n\t"
      "lw a2, 16(t0)\n\tlw a3, 20(t0)\n\tlw a4, 24(t0)\n\tlw a5, 28(t0)\n\t"
      "lw a6, 32(t0)\n\tlw a7, 36(t0)\n\tlw s2, 40(t0)\n\tlw s3, 44(t0)\n\t"
      "lw s4, 48(t0)\n\tlw s5, 52(t0)\n\tlw s6, 56(t0)\n\tlw s7, 60(t0)\n\t"
      ".word 0x4E08802Bu\n\t"  // spr.push bank17, 2 banks
      "mv s0, zero\n\tmv s1, zero\n\tmv a0, zero\n\tmv a1, zero\n\t"
      "mv a2, zero\n\tmv a3, zero\n\tmv a4, zero\n\tmv a5, zero\n\t"
      "mv a6, zero\n\tmv a7, zero\n\tmv s2, zero\n\tmv s3, zero\n\t"
      "mv s4, zero\n\tmv s5, zero\n\tmv s6, zero\n\tmv s7, zero\n\t"
      ".word 0x4E08902Bu\n\t"  // spr.pop bank17, 2 banks
      "sw s0, 0(t0)\n\tsw s1, 4(t0)\n\tsw a0, 8(t0)\n\tsw a1, 12(t0)\n\t"
      "sw a2, 16(t0)\n\tsw a3, 20(t0)\n\tsw a4, 24(t0)\n\tsw a5, 28(t0)\n\t"
      "sw a6, 32(t0)\n\tsw a7, 36(t0)\n\tsw s2, 40(t0)\n\tsw s3, 44(t0)\n\t"
      "sw s4, 48(t0)\n\tsw s5, 52(t0)\n\tsw s6, 56(t0)\n\tsw s7, 60(t0)\n\t"
      ".word 0x0C00002Bu\n\t"  // spr.map b0
      :
      : [p] "r"(io)
      : WINCL, "t0", "memory");
  __asm__ volatile("mv %0, sp" : "=r"(sp1));
  if (sp0 != sp1) return 9;
  for (int i = 0; i < 16; i++)
    if (io[i] != 0xB6000000u + (uint32_t)i) return 9;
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
#elif CASE == 12
  __asm__ volatile(
      ".word 0x8E02802Bu\n\t"  // spr.push bank5 aux=2 (reserved)
      ::: "memory");
  return 0;  // only reached if no trap fired
#elif CASE == 13
  // A Zicsr write to lgpu.sprmap must not move the mapping
  // (the mapping changes only via spr.map). Spike's CSR
  // machinery drops writes to every Xlgpu CSR without
  // trapping (csr_t::write ignores unlogged_write failure in
  // this Spike version, and 0x8DA is not in the read-only
  // quadrant), so the checkable Spike behavior is that the
  // write is IGNORED; the Mesa interpreters fault the same
  // write in their SYSTEM arm. Sequence: map to base 5,
  // attempt a write of 0, read back -- still 5.
  uint32_t v;
  __asm__ volatile(".word 0x0C02802B" ::: WINCL, "memory");  // spr.map b5
  __asm__ volatile(
      "mv t0, zero\n\t"
      "csrw 0x8da, t0\n\t"
      ::: "t0", "memory");
  __asm__ volatile("csrr %0, 0x8da" : "=r"(v));
  __asm__ volatile(".word 0x0C00002B" ::: WINCL, "memory");  // spr.map b0
  return v == 5 ? 0 : 13;
#elif CASE == 14
  // Grill item 4: dquery.samples executes against the same
  // 2-level descriptor as case 10 and returns the record's
  // sample count (1: this model's images are single-sample).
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
  uint32_t ns = 0;
  __asm__ volatile(
      "mv t1, zero\n\t"        // x6: image handle 0
      ".word 0x10032F2Bu\n\t"  // dquery.samples rd=30 rs1=t1
      "mv %[ns], t5\n\t"
      : [ns] "=r"(ns)
      :
      : "t1", "t5", "memory");
  return ns == 1 ? 0 : 14;
#elif CASE == 15
  static uint32_t io[16];
  for (int i = 0; i < 8; i++) {
    io[i] = 0xE3000000u + (uint32_t)i;      // E: bank 3 pattern
    io[8 + i] = 0xF0000000u + (uint32_t)i;  // F: bank 0 pattern
  }
  __asm__ volatile(
      "mv t0, %[p]\n\t"
      ".word 0x0C01802Bu\n\t"  // spr.map b3
      "lw s0, 0(t0)\n\tlw s1, 4(t0)\n\tlw a0, 8(t0)\n\tlw a1, 12(t0)\n\t"
      "lw a2, 16(t0)\n\tlw a3, 20(t0)\n\tlw a4, 24(t0)\n\tlw a5, 28(t0)\n\t"
      ".word 0x0E01802Bu\n\t"  // spr.push b3 (while mapped at 3)
      ".word 0x0C00002Bu\n\t"  // spr.map b0
      // bank 0 <- F
      "lw s0, 32(t0)\n\tlw s1, 36(t0)\n\tlw a0, 40(t0)\n\tlw a1, 44(t0)\n\t"
      "lw a2, 48(t0)\n\tlw a3, 52(t0)\n\tlw a4, 56(t0)\n\tlw a5, 60(t0)\n\t"
      ".word 0x0E01902Bu\n\t"  // spr.pop b3 (while mapped at 0)
      // bank 0 readback (expect F) over io[8..15]
      "sw s0, 32(t0)\n\tsw s1, 36(t0)\n\tsw a0, 40(t0)\n\tsw a1, 44(t0)\n\t"
      "sw a2, 48(t0)\n\tsw a3, 52(t0)\n\tsw a4, 56(t0)\n\tsw a5, 60(t0)\n\t"
      ".word 0x0C01802Bu\n\t"  // spr.map b3
      // bank 3 readback (expect E) over io[0..7]
      "sw s0, 0(t0)\n\tsw s1, 4(t0)\n\tsw a0, 8(t0)\n\tsw a1, 12(t0)\n\t"
      "sw a2, 16(t0)\n\tsw a3, 20(t0)\n\tsw a4, 24(t0)\n\tsw a5, 28(t0)\n\t"
      ".word 0x0C00002Bu\n\t"  // spr.map b0
      :
      : [p] "r"(io)
      : WINCL, "t0", "memory");
  for (int i = 0; i < 8; i++) {
    if (io[i] != 0xE3000000u + (uint32_t)i) return 15;
    if (io[8 + i] != 0xF0000000u + (uint32_t)i) return 15;
  }
  return 0;
#else  // CASE == 16
  // 4x4 RGBA8 image, texel (x,y) = {x*40, y*40, 7, 255};
  // one level; nearest + clamp-to-edge sampler.
  for (int y = 0; y < 4; y++)
    for (int x = 0; x < 4; x++) {
      uint8_t* t = texels + (y * 4 + x) * 4;
      t[0] = (uint8_t)(x * 40);
      t[1] = (uint8_t)(y * 40);
      t[2] = 7;
      t[3] = 255;
    }
  {
    uint8_t* d = img_tab;
    uint64_t base = (uint64_t)(uintptr_t)texels;
    uint32_t rs = 16, is = 64, w = 4, h = 4, dep = 1;
    memcpy(d + 0, &base, 8);
    memcpy(d + 8, &rs, 4);
    memcpy(d + 12, &is, 4);
    memcpy(d + 16, &w, 4);
    memcpy(d + 20, &h, 4);
    memcpy(d + 24, &dep, 4);
    d[28] = 1;  // format R8G8B8A8_UNORM
    d[29] = 2;  // target 2D
    d[30] = 0;  // tiling linear
    d[31] = 1;  // levels
  }
  samp_tab[0] = 2;  // wrap_s CLAMP_TO_EDGE
  samp_tab[1] = 2;  // wrap_t CLAMP_TO_EDGE
  samp_tab[2] = 0;  // wrap_r
  samp_tab[3] = 0;  // min_filter NEAREST
  samp_tab[4] = 0;  // mag_filter NEAREST
  samp_tab[5] = 2;  // mip_filter NONE
  samp_tab[6] = 0;  // compare off
  __asm__ volatile("csrw 0x8f1, %0" ::"r"((uint64_t)(uintptr_t)img_tab));
  __asm__ volatile("csrw 0x8f2, %0" ::"r"((uint64_t)sizeof(img_tab)));
  __asm__ volatile("csrw 0x8f3, %0" ::"r"((uint64_t)(uintptr_t)samp_tab));
  __asm__ volatile("csrw 0x8f4, %0" ::"r"((uint64_t)sizeof(samp_tab)));
  static uint32_t io[8];
  {
    float fu = 0.375f;  // texel-center coordinate of texel 1
    memcpy(&io[0], &fu, 4);
    memcpy(&io[1], &fu, 4);
    io[2] = 0;  // lod slot (unused by tex.sample)
  }
  __asm__ volatile(
      "mv t0, %[p]\n\t"
      ".word 0x0C01802Bu\n\t"  // spr.map b3
      "lw s0, 0(t0)\n\t"       // bank 3 slot 0 = u
      "lw s1, 4(t0)\n\t"       // bank 3 slot 1 = v
      "lw a0, 8(t0)\n\t"       // bank 3 slot 2 = lod
      "mv t1, zero\n\t"        // image handle 0
      "mv t2, zero\n\t"        // sampler handle 0 (t2, grill item 3)
      ".word 0x063302ABu\n\t"  // tex.sample dbank5 rs1=t1 sbank3
      // bank 5 is the third window bank at base 3: x24..x27
      "sw s8, 16(t0)\n\tsw s9, 20(t0)\n\tsw s10, 24(t0)\n\tsw s11, 28(t0)\n\t"
      ".word 0x0C00002Bu\n\t"  // spr.map b0
      :
      : [p] "r"(io)
      : WINCL, "t0", "t1", "t2", "memory");
  {
    float er = 40.0f / 255.0f, eb = 7.0f / 255.0f;
    uint32_t erbits, ebbits;
    memcpy(&erbits, &er, 4);
    memcpy(&ebbits, &eb, 4);
    if (io[4] != erbits) return 16;
    if (io[5] != erbits) return 16;
    if (io[6] != ebbits) return 16;
    if (io[7] != 0x3F800000u) return 16;  // alpha = 1.0f
  }
  return 0;
#endif
}
