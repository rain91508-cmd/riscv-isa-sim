// tex_illegal.c -- S3 negative tests: each CASE must trap with an
// illegal instruction (the start.S trap handler exits via tohost with
// code 0xEE = 238). Reaching main's return means NO trap -> failure.
//   CASE 1: image handle out of bounds (handle == table bytes)
//   CASE 2: tex funct3 = 2 (sample.bias, out of Spike S3 scope)
//   CASE 3: sampler handle misaligned (8, not a multiple of 16)
// Tables are zero-filled statics; the bounds/alignment checks in the
// extlib fire before any descriptor field is trusted (CASE 2 programs
// minimally valid level-0 fields so only the funct3 check can fire).
#include <stdint.h>
#include <stddef.h>
#include <string.h>

void* memset(void* d, int v, size_t n) {
  unsigned char* p = d;
  while (n--) *p++ = (unsigned char)v;
  return d;
}
void* memcpy(void* d, const void* s, size_t n) {
  unsigned char* p = d;
  const unsigned char* q = s;
  while (n--) *p++ = *q++;
  return d;
}

static uint8_t img_tab[9 * 32];
static uint8_t samp_tab[16];
static uint8_t texel[4] = {10, 20, 30, 255};

#ifndef CASE
#define CASE 1
#endif

int main(void) {
  // Minimal level-0 descriptor: 1x1 RGBA8 2D, levels = 1.
  uint64_t base = (uint64_t)(uintptr_t)texel;
  memcpy(img_tab + 0, &base, 8);
  uint32_t four = 4, one = 1;
  memcpy(img_tab + 8, &four, 4);
  memcpy(img_tab + 12, &four, 4);
  memcpy(img_tab + 16, &one, 4);
  memcpy(img_tab + 20, &one, 4);
  memcpy(img_tab + 24, &one, 4);
  img_tab[28] = 1;
  img_tab[29] = 2;
  img_tab[31] = 1;

  __asm__ volatile("csrw 0x8f1, %0" ::"r"((uint64_t)(uintptr_t)img_tab));
  __asm__ volatile("csrw 0x8f2, %0" ::"r"((uint64_t)sizeof(img_tab)));
  __asm__ volatile("csrw 0x8f3, %0" ::"r"((uint64_t)(uintptr_t)samp_tab));
  __asm__ volatile("csrw 0x8f4, %0" ::"r"((uint64_t)sizeof(samp_tab)));

  uint64_t ih = 0, sh = 0;
#if CASE == 1
  ih = sizeof(img_tab);  // handle + 32 > table bytes
#elif CASE == 3
  sh = 8;  // misaligned sampler handle
#endif
  uint32_t half = 0x3F000000u;  // 0.5f
  // Landing 3: the image handle rides t1 (x6), the sampler
  // handle t2 (x7); the coords stage through the window into
  // SPR bank 3 (irrelevant here — every case traps on a check
  // that fires before the slots are read, except CASE 2's
  // funct3 check, which fires first of all).
  __asm__ volatile(
      "mv t1, %[ih]\n\tmv t2, %[sh]\n\t"
      "mv s8, %[h]\n\tmv s9, %[h]\n\t"
      ".word 0x0C01802Bu\n\t"  // spr.map b3
      "mv s0, s8\n\tmv s1, s9\n\t"
#if CASE == 2
      ".word 0x063322ABu\n\t"  // enc_tex(funct3=2, dst=5, rs1=t1, src=3)
#else
      ".word 0x063302ABu\n\t"  // enc_tex(funct3=0, dst=5, rs1=t1, src=3)
#endif
      :
      : [ih] "r"(ih), [sh] "r"(sh), [h] "r"(half)
      : "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
        "s8", "s9", "s10", "s11", "a0", "a1", "a2", "a3",
        "a4", "a5", "a6", "a7", "t3", "t4", "t5", "t6",
        "t1", "t2", "memory");
  return 0;  // only reached if no trap fired
}
