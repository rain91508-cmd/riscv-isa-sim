// stex_directed.c -- sparse-residency (stex group, tag 0x05)
// directed tests for the Spike model, after the 2026-12-07
// un-reservation ruling: per-form scope mirrors tex exactly.
//   CASE 1: stex.sample      (funct3 0) executes: texel written
//           to f[base..base+3], residency (resident constant 1)
//           to f[base+4] -- f12 is preloaded with garbage to
//           prove the write lands.
//   CASE 2: stex.sample.lod  (funct3 1) executes: the lod input
//           at f[base+4] is consumed, then overwritten by the
//           residency write -- lod 0.0f in, 0x00000001 out.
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
  uint32_t pre = 0xDEADBEEFu;  // garbage in the residency slot
#else
  uint32_t pre = 0;            // lod input 0.0f at f[base+4]
#endif
  uint32_t r0, r1, r2, r3, r4;
  __asm__ volatile(
      "mv a0, zero\n\tmv a1, zero\n\t"
      "fmv.w.x f8, %[ub]\n\tfmv.w.x f9, %[vb]\n\t"
      "fmv.w.x f10, zero\n\tfmv.w.x f11, zero\n\tfmv.w.x f12, %[pre]\n\t"
#if CASE == 1
      ".word 0x0AB5042Bu\n\t"  // stex.sample     base=8 rs1=a0 rs2=a1
#else
      ".word 0x0AB5142Bu\n\t"  // stex.sample.lod base=8 rs1=a0 rs2=a1
#endif
      "fmv.x.w %[r0], f8\n\tfmv.x.w %[r1], f9\n\t"
      "fmv.x.w %[r2], f10\n\tfmv.x.w %[r3], f11\n\tfmv.x.w %[r4], f12\n\t"
      : [r0] "=r"(r0), [r1] "=r"(r1), [r2] "=r"(r2), [r3] "=r"(r3),
        [r4] "=r"(r4)
      : [ub] "r"(ub), [vb] "r"(vb), [pre] "r"(pre)
      : "a0", "a1", "f8", "f9", "f10", "f11", "f12", "memory");
  int fails = 0;
  if (r0 != exp[0]) fails++;
  if (r1 != exp[1]) fails++;
  if (r2 != exp[2]) fails++;
  if (r3 != exp[3]) fails++;
  if (r4 != 1u) fails++;  // residency: resident constant at f[base+4]
  return fails;
}
#else
int main(void) {
  uint32_t half = 0x3F000000u;  // 0.5f
  __asm__ volatile(
      "fmv.w.x f8, %[h]\n\tfmv.w.x f9, %[h]\n\t"
      "fmv.w.x f10, zero\n\tfmv.w.x f11, zero\n\tfmv.w.x f12, zero\n\t"
#if CASE == 3
      ".word 0x8AB5342Bu\n\t"  // stex.gather      base=8 rs1=a0 rs2=a1 aux=2
#elif CASE == 4
      ".word 0x0AB5542Bu\n\t"  // stex.load        base=8 rs1=a0 rs2=a1
#else
      ".word 0x0AB5242Bu\n\t"  // stex.sample.bias base=8 rs1=a0 rs2=a1
#endif
      :
      : [h] "r"(half)
      : "f8", "f9", "f10", "f11", "f12", "memory");
  return 0;  // only reached if no trap fired
}
#endif
