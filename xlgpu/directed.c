// directed.c — directed bare-metal base-ISA validation for the Spike
// oracle build (S2 Task 2 fallback path, used alongside the prebuilt
// riscv-tests binaries). One ELF per group via -DGROUP=<id>; each test
// self-checks and returns 0 on pass, (group * 100 + subcase) on failure.
//
// Groups: 1=I 2=M 3=A+Zacas 4=F(Zfinx) 5=D(Zdinx) 6=Zba 7=Zbb 8=Zbs
//         9=C 10=H(Zhinx)
//
// Landing 1 (2026-12-12): the base pivoted RV64IMAFD -> RV32GC +
// Zfinx/Zdinx/Zhinx/Zhinxmin + Zacas. The groups validate the new
// base as Spike executes it: 32-bit integer forms (the W forms are
// gone), FP arithmetic on the x register file (f-reg names in the
// asm are the same register numbers in x names; fmv cross-file
// moves do not exist -- staging is a plain mv), doubles in even-odd
// x pairs, halves NaN-boxed in the low half of an x register, and
// AMOCAS.W/D in the A group.
#include <stdint.h>

#define CHECK(cond, sub) do { if (!(cond)) return GROUP * 100 + (sub); } while (0)

static uint32_t a_sink;

#if GROUP == 1
int main(void) {
  uint32_t r;
  __asm__ volatile("li t0, 40\n\tli t1, 2\n\tadd %0, t0, t1" : "=r"(r));
  CHECK(r == 42, 1);
  __asm__ volatile("li t0, -1\n\taddi %0, t0, 1" : "=r"(r));
  CHECK((int32_t)r == 0, 2);
  __asm__ volatile("li t0, 0x12345678\n\tli t1, 0x0f0f0f0f\n\txor %0, t0, t1" : "=r"(r));
  CHECK(r == 0x1D3B5977u, 3);
  __asm__ volatile("li t0, 7\n\tslli %0, t0, 28" : "=r"(r));
  CHECK(r == 0x70000000u, 4);
  __asm__ volatile("li t0, -16\n\tsrai %0, t0, 2" : "=r"(r));
  CHECK((int32_t)r == -4, 5);
  // load/store roundtrip
  static uint32_t buf[2];
  __asm__ volatile("li t0, 0x11223344\n\tsw t0, 0(%1)\n\tlw %0, 0(%1)" : "=r"(r) : "r"(buf));
  CHECK(r == 0x11223344u, 6);
  __asm__ volatile("li t0, 0x55667788\n\tsw t0, 4(%1)\n\tlw %0, 4(%1)" : "=r"(r) : "r"(buf));
  CHECK(r == 0x55667788u, 7);
  // branch taken/not-taken
  __asm__ volatile("li t0, 1\n\tli t1, 2\n\tblt t0, t1, 1f\n\tli %0, 0\n\tj 2f\n1:\n\tli %0, 1\n2:" : "=r"(r));
  CHECK(r == 1, 8);
  return 0;
}
#elif GROUP == 2
int main(void) {
  uint32_t r;
  __asm__ volatile("li t0, -6\n\tli t1, 7\n\tmul %0, t0, t1" : "=r"(r));
  CHECK((int32_t)r == -42, 1);
  __asm__ volatile("li t0, -84\n\tli t1, 2\n\tdiv %0, t0, t1" : "=r"(r));
  CHECK((int32_t)r == -42, 2);
  __asm__ volatile("li t0, 100\n\tli t1, 7\n\tremu %0, t0, t1" : "=r"(r));
  CHECK(r == 2, 3);
  __asm__ volatile("li t0, 0x80000000\n\tli t1, 2\n\tmulhu %0, t0, t1" : "=r"(r));
  CHECK(r == 1, 4);
  __asm__ volatile("li t0, -7\n\tli t1, 2\n\trem %0, t0, t1" : "=r"(r));
  CHECK((int32_t)r == -1, 5);
  __asm__ volatile("li t0, 0x10000\n\tli t1, 0x10000\n\tmulh %0, t0, t1" : "=r"(r));
  CHECK(r == 1, 6);
  return 0;
}
#elif GROUP == 3
static volatile uint32_t cell;
static volatile uint64_t cell2 __attribute__((aligned(8)));
int main(void) {
  uint32_t r, r2;
  cell = 10;
  __asm__ volatile("la t2, cell\n\tli t1, 5\n\tamoadd.w %0, t1, (t2)\n\tlw %1, 0(t2)" : "=r"(r), "=r"(r2));
  CHECK(r == 10 && r2 == 15, 1);
  __asm__ volatile("la t2, cell\n\tamoswap.w %0, zero, (t2)\n\tlw %1, 0(t2)" : "=r"(r), "=r"(r2));
  CHECK(r == 15 && r2 == 0, 2);
  // lr/sc success path
  __asm__ volatile("la t2, cell\n\tli t1, 77\n"
                   "1:\n\tlr.w %0, (t2)\n\tsc.w t3, t1, (t2)\n\tbnez t3, 1b\n\tlw %1, 0(t2)"
                   : "=r"(r), "=r"(r2));
  CHECK(r2 == 77, 3);
  __asm__ volatile("la t2, cell\n\tli t1, 0xff\n\tamoor.w %0, t1, (t2)" : "=r"(r));
  CHECK(r == 77, 4);
  // amocas.w (Zacas): rd operand = expected, rs2 operand = new value;
  // the old value lands in rd. cell holds 0xff here.
  __asm__ volatile("li t0, 0xff\n\tli t1, 0x1234\n\tla t2, cell\n\t"
                   "amocas.w t0, t1, (t2)\n\tmv %0, t0\n\tlw %1, 0(t2)"
                   : "=r"(r), "=r"(r2));
  CHECK(r == 0xff && r2 == 0x1234, 5);
  // amocas.w with a stale expected value: no write, old value back.
  __asm__ volatile("li t0, 0x9999\n\tli t1, 0x5555\n\tla t2, cell\n\t"
                   "amocas.w t0, t1, (t2)\n\tmv %0, t0\n\tlw %1, 0(t2)"
                   : "=r"(r), "=r"(r2));
  CHECK(r == 0x1234 && r2 == 0x1234, 6);
  // amocas.d: even-odd pairs (comparand in s0/s1, new in s2/s3).
  cell2 = 0x1122334455667788ull;
  uint64_t old;
  uint32_t lo, hi;
  __asm__ volatile("li s0, 0x55667788\n\tli s1, 0x11223344\n\t"
                   "li s2, 0x99aabbcc\n\tli s3, 0xdeadbeef\n\t"
                   "la t2, cell2\n\tamocas.d s0, s2, (t2)\n\t"
                   "mv %0, s0\n\tmv %1, s1\n\tlw %2, 0(t2)\n\tlw %3, 4(t2)"
                   : "=r"(lo), "=r"(hi), "=r"(r), "=r"(r2)
                   :: "s0", "s1", "s2", "s3", "memory");
  old = (uint64_t)lo | ((uint64_t)hi << 32);
  CHECK(old == 0x1122334455667788ull, 7);
  CHECK(r == 0x99aabbccu && r2 == 0xdeadbeefu, 8);
  return 0;
}
#elif GROUP == 4
int main(void) {
  uint32_t bits;
  // 1.5f + 2.25f = 3.75f (staged into the x file: no fmv exists)
  __asm__ volatile("li t0, 0x3FC00000\n\tmv s0, t0\n\tli t0, 0x40100000\n\tmv s1, t0\n\t"
                   "fadd.s a0, s0, s1\n\tmv %0, a0" : "=r"(bits) :: "t0", "s0", "s1", "a0");
  CHECK(bits == 0x40700000u, 1);
  // flw roundtrip of -0.5f (flw loads into an x register under
  // Zfinx; clang's assembler rejects the GPR spelling of flw, so
  // the word is emitted directly: flw s0, 0(a0) = 0x00052407)
  static const float neg_half = -0.5f;
  __asm__ volatile("mv a0, %1\n\t.word 0x00052407\n\tmv %0, s0" : "=r"(bits) : "r"(&neg_half) : "a0", "s0");
  CHECK(bits == 0xBF000000u, 2);
  // fmul.s: 2.0f * 2.0f = 4.0f, input staged from its bit pattern
  __asm__ volatile("li t0, 0x40000000\n\tmv s0, t0\n\tfmul.s s0, s0, s0\n\tmv %0, s0"
                   : "=r"(bits) :: "t0", "s0");
  CHECK(bits == 0x40800000u, 3);
  // fdiv.s: 7.0 / 2.0 = 3.5
  __asm__ volatile("li t0, 0x40E00000\n\tmv s0, t0\n\tli t0, 0x40000000\n\tmv s1, t0\n\t"
                   "fdiv.s a0, s0, s1\n\tmv %0, a0" : "=r"(bits) :: "t0", "s0", "s1", "a0");
  CHECK(bits == 0x40600000u, 4);
  // fcvt.w.s: (int)3.75f == 3
  int32_t iv;
  __asm__ volatile("li t0, 0x40700000\n\tmv s0, t0\n\tfcvt.w.s %0, s0, rtz" : "=r"(iv) :: "t0", "s0");
  CHECK(iv == 3, 5);
  return 0;
}
#elif GROUP == 5
int main(void) {
  uint32_t lo, hi;
  uint64_t bits;
  // 1.5 + 2.25 = 3.75 in double; pairs (s0,s1), (s2,s3) -> (a0,a1)
  __asm__ volatile("li t0, 0x00000000\n\tmv s0, t0\n\tli t0, 0x3FF80000\n\tmv s1, t0\n\t"
                   "li t0, 0x00000000\n\tmv s2, t0\n\tli t0, 0x40020000\n\tmv s3, t0\n\t"
                   "fadd.d a0, s0, s2\n\tmv %0, a0\n\tmv %1, a1"
                   : "=r"(lo), "=r"(hi) :: "t0", "s0", "s1", "s2", "s3", "a0", "a1");
  bits = (uint64_t)lo | ((uint64_t)hi << 32);
  CHECK(bits == 0x400E000000000000ull, 1);
  static const double two = 2.0;
  // fld s0, 0(a0) = 0x00053407 as a .word (same clang quirk as flw)
  __asm__ volatile("mv a0, %2\n\t.word 0x00053407\n\tfsqrt.d s2, s0\n\tmv %0, s2\n\tmv %1, s3"
                   : "=r"(lo), "=r"(hi) : "r"(&two) : "a0", "s0", "s1", "s2", "s3");
  bits = (uint64_t)lo | ((uint64_t)hi << 32);
  // sqrt(2) double bits
  CHECK(bits == 0x3FF6A09E667F3BCDull, 2);
  int32_t iv;
  __asm__ volatile("li t0, 0x00000000\n\tmv s0, t0\n\tli t0, 0x400E0000\n\tmv s1, t0\n\t"
                   "fcvt.w.d %0, s0, rtz" : "=r"(iv) :: "t0", "s0", "s1");
  CHECK(iv == 3, 3);
  return 0;
}
#elif GROUP == 6
int main(void) {
  uint32_t r;
  // sh1add: (5 << 1) + 100 = 110
  __asm__ volatile("li t0, 5\n\tli t1, 100\n\tsh1add %0, t0, t1" : "=r"(r));
  CHECK(r == 110, 1);
  __asm__ volatile("li t0, 5\n\tli t1, 100\n\tsh2add %0, t0, t1" : "=r"(r));
  CHECK(r == 120, 2);
  __asm__ volatile("li t0, 5\n\tli t1, 100\n\tsh3add %0, t0, t1" : "=r"(r));
  CHECK(r == 140, 3);
  // the Zba .uw forms are RV64-only; a negative sh2add instead:
  // (-3 << 2) + 7 = -5
  __asm__ volatile("li t0, -3\n\tli t1, 7\n\tsh2add %0, t0, t1" : "=r"(r));
  CHECK((int32_t)r == -5, 4);
  return 0;
}
#elif GROUP == 7
int main(void) {
  uint32_t r;
  __asm__ volatile("li t0, 0x1000\n\tclz %0, t0" : "=r"(r));
  CHECK(r == 19, 1);
  __asm__ volatile("li t0, 0x8000\n\tctz %0, t0" : "=r"(r));
  CHECK(r == 15, 2);
  __asm__ volatile("li t0, 0xF0F0\n\tcpop %0, t0" : "=r"(r));
  CHECK(r == 8, 3);
  __asm__ volatile("li t0, -5\n\tli t1, 3\n\tmin %0, t0, t1" : "=r"(r));
  CHECK((int32_t)r == -5, 4);
  __asm__ volatile("li t0, -5\n\tli t1, 3\n\tmaxu %0, t0, t1" : "=r"(r));
  CHECK(r == 0xFFFFFFFBu, 5);
  __asm__ volatile("li t0, 0x80\n\tsext.b %0, t0" : "=r"(r));
  CHECK((int32_t)r == -128, 6);
  __asm__ volatile("li t0, 0x8000\n\tsext.h %0, t0" : "=r"(r));
  CHECK((int32_t)r == -32768, 7);
  // rol/ror: rol(0x80000001, 1) = 3
  __asm__ volatile("li t0, 0x80000001\n\tli t1, 1\n\trol %0, t0, t1" : "=r"(r));
  CHECK(r == 3, 8);
  __asm__ volatile("li t0, 3\n\tli t1, 1\n\tror %0, t0, t1" : "=r"(r));
  CHECK(r == 0x80000001u, 9);
  __asm__ volatile("li t0, 0xFF00FF00\n\tli t1, 0x0F0F0F0F\n\tandn %0, t0, t1" : "=r"(r));
  CHECK(r == 0xF000F000u, 10);
  // (clzw was the eleventh check pre-pivot; the W forms are
  // RV64-only — on RV32 clz above is the 32-bit count.)
  return 0;
}
#elif GROUP == 8
int main(void) {
  uint32_t r;
  __asm__ volatile("li t0, 0\n\tli t1, 5\n\tbset %0, t0, t1" : "=r"(r));
  CHECK(r == 32, 1);
  __asm__ volatile("li t0, -1\n\tli t1, 5\n\tbclr %0, t0, t1" : "=r"(r));
  CHECK(r == 0xFFFFFFDFu, 2);
  __asm__ volatile("li t0, 0\n\tbinvi %0, t0, 31" : "=r"(r));
  CHECK(r == 0x80000000u, 3);
  __asm__ volatile("li t0, 0x80000000\n\tli t1, 31\n\tbext %0, t0, t1" : "=r"(r));
  CHECK(r == 1, 4);
  __asm__ volatile("li t0, 0x10\n\tbexti %0, t0, 4" : "=r"(r));
  CHECK(r == 1, 5);
  __asm__ volatile("li t0, 0\n\tbseti %0, t0, 0" : "=r"(r));
  CHECK(r == 1, 6);
  return 0;
}
#elif GROUP == 9
// C (part of the RV32GC base): the inline-asm mnemonics below must
// assemble to 16-bit encodings (verified with llvm-objdump in the
// build log: c.* instructions shown).
static uint32_t cbuf[2] __attribute__((used));
int main(void) {
  uint32_t r;
  __asm__ volatile("li t0, 5\n\tc.addi t0, 3\n\tmv %0, t0" : "=r"(r));
  CHECK(r == 8, 1);
  // c.sw/c.lw (quadrant 0) only encode registers x8-x15: use s1/s0/a0.
  __asm__ volatile("li s1, 0x11223344\n\tla s0, cbuf\n\tc.sw s1, 0(s0)\n\tc.lw a0, 0(s0)\n\tmv %0, a0" : "=r"(r) :: "s0", "s1", "a0", "memory");
  CHECK(r == 0x11223344u, 2);
  __asm__ volatile("li t0, 3\n\tli t1, 4\n\tc.add t0, t1\n\tmv %0, t0" : "=r"(r));
  CHECK(r == 7, 3);
  __asm__ volatile("li t0, 9\n\tc.mv %0, t0" : "=r"(r));
  CHECK(r == 9, 4);
  __asm__ volatile("c.li t0, -1\n\tmv %0, t0" : "=r"(r));
  CHECK((int32_t)r == -1, 5);
  __asm__ volatile("li t0, 1\n\tc.slli t0, 10\n\tmv %0, t0" : "=r"(r));
  CHECK(r == 1024, 6);
  return 0;
}
#elif GROUP == 10
int main(void) {
  uint32_t bits;
  // flh roundtrip + fadd.h: 1.5h + 2.25h = 3.75h
  // hand-checked half bit patterns: 1.5=0x3E00, 2.25=0x4080, 3.75=0x4380.
  // The result register holds the half NaN-boxed (upper bits all
  // ones) under Zhinx, so the readback compares the full word.
  static const uint16_t h15 = 0x3E00, h225 = 0x4080;
  static uint16_t hout;
  // flh/fsh as .word encodings (same clang GPR-spelling quirk):
  //   flh s0, 0(a0) = 0x00051407, flh s1, 0(a1) = 0x00059487,
  //   fsh a0, 0(a2) = 0x00A61027.
  __asm__ volatile("mv a0, %1\n\tmv a1, %2\n\tmv a2, %3\n\t"
                   ".word 0x00051407\n\t.word 0x00059487\n\t"
                   "fadd.h a0, s0, s1\n\t.word 0x00A61027\n\tmv %0, a0"
                   : "=r"(bits) : "r"(&h15), "r"(&h225), "r"(&hout)
                   : "a0", "a1", "a2", "s0", "s1", "memory");
  CHECK(bits == 0xFFFF4380u, 1);
  CHECK(hout == 0x4380u, 2);
  // fcvt.s.h: 1.5h -> 1.5f = 0x3FC00000
  __asm__ volatile("mv a0, %1\n\t.word 0x00051407\n\tfcvt.s.h s1, s0\n\tmv %0, s1" : "=r"(bits) : "r"(&h15) : "a0", "s0", "s1");
  CHECK(bits == 0x3FC00000u, 3);
  return 0;
}
#else
#error "GROUP not set"
#endif
