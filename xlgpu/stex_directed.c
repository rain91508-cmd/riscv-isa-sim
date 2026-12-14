// stex_directed.c -- sparse-residency (stex group, tag 0x05)
// directed tests for the Spike model, after the 2026-12-07
// un-reservation ruling: per-form scope mirrors tex exactly.
//   CASE 1: stex.sample      (funct3 0) executes: texel written
//           to destination bank slots 0..3, residency (resident
//           constant 1) to destination slot 4 (Landing 3 bank
//           model; operands stage through the window into
//           source bank 3, results land in bank 5).
//   CASE 2: stex.sample.lod  (funct3 1) executes: the lod input
//           at source slot 2 is consumed; the residency write
//           lands at destination slot 4 as in case 1.
//   CASE 3: stex.gather      (funct3 3, aux 2) traps, as
//           tex.gather does in this model's scope.
//   CASE 4: stex.load        (funct3 5) traps, as tex.load does.
//   CASE 5: stex.sample.bias (funct3 2) traps, as
//           tex.sample.bias does.
// Negative cases exit via the start.S trap handler (tohost
// 0xEE = 238); reaching main's return means NO trap -> failure.
// Positive cases build a 4x4 RGBA8 texture (1 level) plus the
// descriptor tables in guest memory and publish them through
// the harness-only CSRs 0x8F1..0x8F4, mirroring tex_harness.c.
// The sampler is NEAREST / CLAMP_TO_EDGE, so (u, v) = (0.5,
// 0.25) selects texel (2, 1) by itrunc; expected channel values
// are the model's own byte/255.0f. Positive cases return the
// number of failed checks (0 = pass). Negative cases program
// no tables: do_stex traps on funct3 before any operand is
// trusted.
#include <stdint.h>
#include <stddef.h>

#ifndef CASE
#define CASE 1
#endif

#if CASE == 1 || CASE == 2
// No libc under -nostdlib: local memcpy (as in tex_harness.c).
void* memcpy(void* d, const void* s, size_t n) {
  unsigned char* p = d;
  const unsigned char* q = s;
  while (n--) *p++ = *q++;
  return d;
}

// 4x4 RGBA8 texture; texel byte(x, y, c) = 40x + 10y + 3c + 5.
static uint8_t texdata[4 * 4 * 4];
static uint8_t img_tab[32];
static uint8_t samp_tab[16];

static void put32(uint8_t* p, uint32_t v) { memcpy(p, &v, 4); }
static void put64(uint8_t* p, uint64_t v) { memcpy(p, &v, 8); }
static uint32_t fbits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

int main(void) {
  for (int y = 0; y < 4; y++)
    for (int x = 0; x < 4; x++)
      for (int c = 0; c < 4; c++)
        texdata[(y * 4 + x) * 4 + c] = (uint8_t)(40 * x + 10 * y + 3 * c + 5);

  put64(img_tab + 0, (uint64_t)(uintptr_t)texdata);
  put32(img_tab + 8, 16);   // row_stride
  put32(img_tab + 12, 64);  // img_stride
  put32(img_tab + 16, 4);   // width
  put32(img_tab + 20, 4);   // height
  put32(img_tab + 24, 1);   // depth
  img_tab[28] = 1;          // format R8G8B8A8_UNORM
  img_tab[29] = 2;          // target 2D
  img_tab[30] = 0;          // tiling linear
  img_tab[31] = 1;          // levels

  samp_tab[0] = 2;         // wrap_s CLAMP_TO_EDGE
  samp_tab[1] = 2;         // wrap_t CLAMP_TO_EDGE
  samp_tab[2] = 0;         // wrap_r
  samp_tab[3] = 0;         // min_filter NEAREST
  samp_tab[4] = 0;         // mag_filter NEAREST
  samp_tab[5] = 0;         // mip_filter NEAREST
  samp_tab[6] = 0;         // compare_func none
  samp_tab[7] = 0;         // max_aniso
  put32(samp_tab + 8, 0);  // lod_bias 0.0f
  samp_tab[12] = 0;        // min_lod 0.0
  samp_tab[13] = 240;      // max_lod 15.0

  // Publish the tables to the extlib (harness-only CSRs, see xlgpu.cc).
  __asm__ volatile("csrw 0x8f1, %0" ::"r"((uint64_t)(uintptr_t)img_tab));
  __asm__ volatile("csrw 0x8f2, %0" ::"r"((uint64_t)sizeof(img_tab)));
  __asm__ volatile("csrw 0x8f3, %0" ::"r"((uint64_t)(uintptr_t)samp_tab));
  __asm__ volatile("csrw 0x8f4, %0" ::"r"((uint64_t)sizeof(samp_tab)));

  // Expected: texel (2, 1), channels byte/255.0f; residency 1.
  uint32_t exp[4];
  for (int c = 0; c < 4; c++)
    exp[c] = fbits((float)(uint8_t)(40 * 2 + 10 * 1 + 3 * c + 5) / 255.0f);

  uint32_t ub = fbits(0.5f), vb = fbits(0.25f);
#if CASE == 1
  uint32_t pre = 0xDEADBEEFu;  // garbage staged at the lod slot
                              // (case 1 carries no lod operand;
                              // the slot is simply never read)
#else
  uint32_t pre = 0;            // lod input 0.0f at source slot 2
#endif
  uint32_t r0, r1, r2, r3, r4;
  // Landing 3: handles in t1 (rs1) and t2 (the sampler
  // register, pinned by grill item 3); u/v/lod stage through
  // the window into SPR source bank 3; results and the
  // residency code are read from destination bank 5's window
  // slots before switching home. Values move through memory
  // via a pointer normalized into t0 (the spr_directed.c
  // discipline: a switch rewrites x8..x31).
  static uint32_t io[8];
  io[0] = ub;
  io[1] = vb;
  io[2] = pre;
  __asm__ volatile(
      "mv t0, %[p]\n\t"
      "mv t1, zero\n\tmv t2, zero\n\t"
      ".word 0x0C01802Bu\n\t"  // spr.map b3
      "lw s0, 0(t0)\n\tlw s1, 4(t0)\n\tlw a0, 8(t0)\n\t"
#if CASE == 1
      ".word 0x0A3302ABu\n\t"  // stex.sample     dst=5 rs1=t1 src=3
#else
      ".word 0x0A3312ABu\n\t"  // stex.sample.lod dst=5 rs1=t1 src=3
#endif
      "sw s8, 12(t0)\n\tsw s9, 16(t0)\n\tsw s10, 20(t0)\n\tsw s11, 24(t0)\n\t"
      "sw t3, 28(t0)\n\t"      // residency at bank 5 slot 4 (x28)
      ".word 0x0C00002Bu\n\t"  // spr.map b0
      :
      : [p] "r"(io)
      : "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
        "s8", "s9", "s10", "s11", "a0", "a1", "a2", "a3",
        "a4", "a5", "a6", "a7", "t3", "t4", "t5", "t6",
        "t0", "t1", "t2", "memory");
  r0 = io[3];
  r1 = io[4];
  r2 = io[5];
  r3 = io[6];
  r4 = io[7];
  int fails = 0;
  if (r0 != exp[0]) fails++;
  if (r1 != exp[1]) fails++;
  if (r2 != exp[2]) fails++;
  if (r3 != exp[3]) fails++;
  if (r4 != 1u) fails++;  // residency: resident constant at dst slot 4
  return fails;
}
#else
int main(void) {
  uint32_t half = 0x3F000000u;  // 0.5f
  __asm__ volatile(
      "mv t1, zero\n\t"
      "mv s8, %[h]\n\tmv s9, %[h]\n\t"
      ".word 0x0C01802Bu\n\t"  // spr.map b3
      "mv s0, s8\n\tmv s1, s9\n\t"
#if CASE == 3
      ".word 0x8A3332ABu\n\t"  // stex.gather      dst=5 rs1=t1 src=3 aux=2
#elif CASE == 4
      ".word 0x0A3352ABu\n\t"  // stex.load        dst=5 rs1=t1 src=3
#else
      ".word 0x0A3322ABu\n\t"  // stex.sample.bias dst=5 rs1=t1 src=3
#endif
      :
      : [h] "r"(half)
      : "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
        "s8", "s9", "s10", "s11", "a0", "a1", "a2", "a3",
        "a4", "a5", "a6", "a7", "t3", "t4", "t5", "t6",
        "t1", "memory");
  return 0;  // only reached if no trap fired
}
#endif
