// harness.c — S2 shader-runner harness: runs ONE lane-0 thread of each
// S1 shader binary on Spike + the Xlgpu extlib and checks the captures
// against the values the Mesa sim produced in S1.
//
// FS entry contract (lgpu_s1_fs.asm / ISA spec section 9):
//   a0 = param block pointer; block = {r,g,b,a} f32 = {1.0, 0.0, 1.0, 1.0}.
//   The shader csrr's pix.x/pix.y/laneid, loads the four floats
//   into the x-register group at x10, rtwrite's RT index from t3
//   (=0), endpgm returns via ra (extlib).
// VS entry contract (lgpu_s1_vs.asm):
//   a1 = input record, a2 = output slot, a3 = stride (32). Pure 32B copy.
//
// Exit code: 0 = all checks pass; otherwise bitmask of failed checks:
//   bit0 FS rtwrite count, bit1 FS rt index, bit2 FS rgba bits,
//   bit3 VS copy mismatch, bit4 zwrite capture, bit5 kill suppression,
//   bit6 identity CSR reads nonzero.
#include <stdint.h>
#include <stddef.h>

// No libc under -nostdlib: local memset/memcmp.
void* memset(void* d, int v, size_t n) {
  unsigned char* p = d;
  while (n--) *p++ = (unsigned char)v;
  return d;
}
int memcmp(const void* a, const void* b, size_t n) {
  const unsigned char *x = a, *y = b;
  while (n--) {
    if (*x != *y) return *x - *y;
    x++; y++;
  }
  return 0;
}

#include "fs_words.h"
#include "vs_words.h"

// Capture layout written by the extlib (see xlgpu.cc).
static volatile uint32_t capture[16];

static const float params[4] = {1.0f, 0.0f, 1.0f, 1.0f};

// VS records: pos vec4 (0.25, -0.5, 0.0, 1.0), color vec4
// (0.125, 0.5, 0.875, 1.0) as raw f32 bit patterns.
static const uint32_t vs_in[8] __attribute__((aligned(8))) = {0x3E800000u, 0xBF000000u, 0x00000000u, 0x3F800000u,
                                  0x3E000000u, 0x3F000000u, 0x3F600000u, 0x3F800000u};
static uint32_t vs_out[8] __attribute__((aligned(8)));

typedef void (*shader0_t)(const void*);
typedef void (*shader3_t)(const void*, const void*, void*, uint64_t);

// Mini word streams for zwrite / kill, encodings from lgpu_isa.py:
//   zwrite x10 = 0x0400152B, kill = 0x0600000B, endpgm = 0x0600100B,
//   rtwrite t3, x10 = 0x040E052B. (Group base 10 = a0..a3:
//   caller-saved, so staging them in main harms nothing.)
static const uint32_t zwrite_prog[] __attribute__((section(".text"))) = {0x0400152Bu, 0x0600100Bu};
static const uint32_t kill_rtwrite_prog[] __attribute__((section(".text"))) = {
    0x0600000Bu, 0x040E052Bu, 0x0600100Bu};

int main(void) {
  int fails = 0;

  // Program the extlib capture address (harness-only CSR 0x8F0).
  __asm__ volatile("csrw 0x8f0, %0" ::"r"((uint64_t)(uintptr_t)capture));

  // ---- FS run -------------------------------------------------------------
  ((shader0_t)lgpu_s1_fs)(params);
  if (capture[0] != 1) fails |= 1;                       // rtwrite count
  if (capture[1] != 0) fails |= 2;                       // rt index
  if (capture[2] != 0x3F800000u || capture[3] != 0x00000000u ||
      capture[4] != 0x3F800000u || capture[5] != 0x3F800000u)
    fails |= 4;                                          // rgba bits

  // Identity CSRs must read lane-0 values (all zero here).
  uint32_t pix_x, pix_y, laneid;
  __asm__ volatile("csrr %0, 0x8d0" : "=r"(pix_x));
  __asm__ volatile("csrr %0, 0x8d1" : "=r"(pix_y));
  __asm__ volatile("csrr %0, 0x8c0" : "=r"(laneid));
  if (pix_x != 0 || pix_y != 0 || laneid != 0) fails |= 64;

  // ---- VS run -------------------------------------------------------------
  memset(vs_out, 0xA5, sizeof(vs_out));
  ((shader3_t)lgpu_s1_vs)(0, vs_in, vs_out, 32);
  if (memcmp(vs_in, vs_out, 32) != 0) fails |= 8;

  // ---- zwrite capture -------------------------------------------------------
  // a0 = 0.5f bits; run {zwrite x10; endpgm}.
  __asm__ volatile("li t0, 0x3F000000\n\tmv a0, t0" ::: "t0", "a0");
  ((void (*)(void))zwrite_prog)();
  if (capture[6] != 1 || capture[7] != 0x3F000000u) fails |= 16;

  // ---- kill suppression -----------------------------------------------------
  // Set the rtwrite group a0..a3 to 1.0f bits, t3 = 0, then
  // {kill; rtwrite t3, x10; endpgm}: rtwrite must be suppressed.
  __asm__ volatile(
      "li t0, 0x3F800000\n\t"
      "mv a0, t0\n\tmv a1, t0\n\tmv a2, t0\n\tmv a3, t0\n\t"
      "li t3, 0" ::: "t0", "a0", "a1", "a2", "a3");
  ((void (*)(void))kill_rtwrite_prog)();
  if (capture[8] != 1 || capture[0] != 1) fails |= 32;  // dead set, count unchanged

  return fails;
}
