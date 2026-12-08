// spr_directed.c -- SPR redesign encodings (spr transfer
// group, tag 0x06; spr push/pop group, tag 0x07) directed
// tests for the Spike model, after the 2026-12-08
// encoding-only pinning (docs/LGPU_SPR_RV32_Design.md,
// isa/lgpu_isa.py). Both groups are RESERVED in this model --
// execution arrives with Landing 2 of the redesign -- so
// every case must trap with an illegal instruction (the
// start.S trap handler exits via tohost with code 0xEE =
// 238), and run_spr.sh additionally checks that the word
// disassembles to its pinned name in the Spike instruction
// log. Reaching main's return means NO trap -> failure.
//   CASE 1: spr.st      bank 5,  base 10, mask 0x11
//   CASE 2: spr.ld      bank 3,  base 8,  mask 0x81
//   CASE 3: spr.st.sync bank 0,  base 0,  mask 0x00 (pure wait)
//   CASE 4: spr.ld.sync bank 31, base 28, mask 0x0F
//   CASE 5: spr.push    bank 17, 2 banks
//   CASE 6: spr.pop     bank 30, 2 banks
// The .word literals are the pin's encodings verbatim
// (enc_sprx / enc_sprpp), in the house style of the tex and
// stex directed tests. No state is programmed: the handlers
// trap before any operand is trusted.
#include <stdint.h>

#ifndef CASE
#define CASE 1
#endif

int main(void) {
  __asm__ volatile(
#if CASE == 1
      ".word 0x0D12852Bu\n\t"  // spr.st      bank=5  base=10 mask=0x11
#elif CASE == 2
      ".word 0x4C11C42Bu\n\t"  // spr.ld      bank=3  base=8  mask=0x81
#elif CASE == 3
      ".word 0x8C00002Bu\n\t"  // spr.st.sync bank=0  base=0  mask=0x00
#elif CASE == 4
      ".word 0xCCFF8E2Bu\n\t"  // spr.ld.sync bank=31 base=28 mask=0x0F
#elif CASE == 5
      ".word 0x4E08802Bu\n\t"  // spr.push    bank=17 banks=2
#else
      ".word 0x4E0F102Bu\n\t"  // spr.pop     bank=30 banks=2
#endif
      ::: "memory");
  return 0;  // only reached if no trap fired
}
