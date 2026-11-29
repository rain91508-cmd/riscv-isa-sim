// sfu_harness.c -- S5 Spike harness for the seven SFU instructions.
//
// Follows the S3 tex pattern: the case table (sfu_cases.h, generated
// by sfu_gen.py) publishes, in guest memory, a per-op selector (the
// instruction word, from lgpu_isa.py enc_sfu with rd = rs1 = f8), an
// array of f32 input bit patterns, and this harness writes the result
// bit patterns back into sfu_outputs[] in guest memory. The extlib
// also prints one "XLgpu sfu.<op> in=... out=..." line per execution;
// sfu_diff.py re-checks those lines bit-for-bit against the reference
// tools/sfu_ref.py outside the guest. Exit code 0 = all cases ran
// (the verdict itself is sfu_diff.py's; a trap exits 238 via start.S).
#include <stdint.h>

#include "sfu_cases.h"

static uint32_t sfu_outputs[SFU_TOTAL_CASES];
// The op selector read from memory for the current op (see header).
static volatile uint32_t sfu_cur_word;

#define SFU_EXEC(WORD)                                                \
  __asm__ volatile("fmv.w.x f8, %[in]\n\t"                            \
                   ".word " #WORD "\n\t"                              \
                   "fmv.x.w %[out], f8\n\t"                           \
                   : [out] "=r"(out)                                  \
                   : [in] "r"(in)                                     \
                   : "f8")

int main(void) {
  for (int op = 0; op < SFU_NUM_OPS; op++) {
    const struct sfu_op_def* def = &sfu_ops[op];
    sfu_cur_word = def->word;  // op selector, from guest memory
    // Guard: the .word constants in the switch below must equal the
    // generated enc_sfu(op, f8, f8) words in the table.
    static const uint32_t expect[SFU_NUM_OPS] = {
        0x4004040Bu, 0x4204040Bu, 0x4404040Bu, 0x4604040Bu,
        0x4804040Bu, 0x4A04040Bu, 0x4C04040Bu};
    if (sfu_cur_word != expect[op]) return 100 + op;
    for (uint32_t i = 0; i < def->count; i++) {
      uint32_t in = sfu_inputs[def->offset + i];
      uint32_t out = 0;
      switch (op) {
        case 0: SFU_EXEC(0x4004040B); break;  // sfu.rcp        f8, f8
        case 1: SFU_EXEC(0x4204040B); break;  // sfu.rsqrt      f8, f8
        case 2: SFU_EXEC(0x4404040B); break;  // sfu.sqrt.approx f8, f8
        case 3: SFU_EXEC(0x4604040B); break;  // sfu.sin        f8, f8
        case 4: SFU_EXEC(0x4804040B); break;  // sfu.cos        f8, f8
        case 5: SFU_EXEC(0x4A04040B); break;  // sfu.exp2       f8, f8
        case 6: SFU_EXEC(0x4C04040B); break;  // sfu.log2       f8, f8
      }
      sfu_outputs[def->offset + i] = out;
    }
  }
  return 0;
}
