// far_harness.c — directed test for setrecon.far (D-ISA-14, adopted
// 2026-11-29). Single-thread Spike semantics: setrecon is a no-op,
// so the test proves the funct7=0x04 form DECODES (before the
// reconciliation it trapped as an illegal instruction, and
// start.S's trap handler exits 0xEE) and that execution continues
// through the following instructions with side effects intact, for
// both a positive offset beyond the 13-bit base range (+80000) and
// a negative one (-80000) — the two directions exercise the
// imm[17:13] field in bits [11:7].
//
// Words (encodings from lgpu/isa/lgpu_isa.py, cross-checked there):
//   setrecon.far +80000 = 0x0988048B
//   setrecon.far -80000 = 0x08780B0B
//   rtwrite t3, x8      = 0x040E042B
//   endpgm              = 0x0600100B
//
// Exit code: 0 = pass; bit0 rtwrite count wrong, bit1 rgba wrong,
// bit2 endpgm count wrong.
#include <stdint.h>
#include <stddef.h>

void* memset(void* d, int v, size_t n) {
  unsigned char* p = d;
  while (n--) *p++ = (unsigned char)v;
  return d;
}

// Capture layout written by the extlib (see xlgpu.cc).
static volatile uint32_t capture[16];

static const uint32_t far_prog[] __attribute__((section(".text"))) = {
    0x0988048Bu, 0x08780B0Bu, 0x040E042Bu, 0x0600100Bu};

int main(void) {
  int fails = 0;
  __asm__ volatile("csrw 0x8f0, %0" ::"r"((uint64_t)(uintptr_t)capture));
  __asm__ volatile(
      "li t0, 0x3F800000\n\t"
      "mv s0, t0\n\tmv s1, t0\n\tmv a0, t0\n\t"
      "mv a1, t0\n\t"
      "li t3, 0" ::: "t0", "s0", "s1", "a0", "a1");
  ((void (*)(void))far_prog)();
  if (capture[0] != 1) fails |= 1;  // rtwrite count
  if (capture[2] != 0x3F800000u || capture[3] != 0x3F800000u ||
      capture[4] != 0x3F800000u || capture[5] != 0x3F800000u)
    fails |= 2;                     // rgba bits (1.0f x4)
  if (capture[9] != 1) fails |= 4;  // endpgm count
  return fails;
}
