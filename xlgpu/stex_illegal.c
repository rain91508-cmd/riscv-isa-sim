// stex_illegal.c -- sparse-residency landing (2026-12-07) negative
// tests for the Spike model: every stex form is RESERVED in this
// model (the iatom precedent) -- each CASE must trap with an illegal
// instruction (the start.S trap handler exits via tohost with code
// 0xEE = 238). Reaching main's return means NO trap -> failure.
//   CASE 1: stex.sample (funct3 0, aux 0)
//   CASE 2: stex.load   (funct3 5, aux 0)
//   CASE 3: stex.gather (funct3 3, aux 2 = component selector)
// do_stex traps before any operand is trusted, so no descriptor
// tables are programmed.
#include <stdint.h>
#include <stddef.h>

#ifndef CASE
#define CASE 1
#endif

int main(void) {
  uint32_t half = 0x3F000000u;  // 0.5f
  __asm__ volatile(
      "fmv.w.x f8, %[h]\n\tfmv.w.x f9, %[h]\n\t"
      "fmv.w.x f10, zero\n\tfmv.w.x f11, zero\n\tfmv.w.x f12, zero\n\t"
#if CASE == 1
      ".word 0x0AB5042Bu\n\t"  // stex.sample base=8 rs1=a0 rs2=a1
#elif CASE == 2
      ".word 0x0AB5542Bu\n\t"  // stex.load   base=8 rs1=a0 rs2=a1
#else
      ".word 0x8AB5342Bu\n\t"  // stex.gather base=8 rs1=a0 rs2=a1 aux=2
#endif
      :
      : [h] "r"(half)
      : "f8", "f9", "f10", "f11", "f12", "memory");
  return 0;  // only reached if no trap fired
}
