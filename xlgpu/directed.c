// directed.c — directed bare-metal base-ISA validation for the Spike
// oracle build (S2 Task 2 fallback path, used alongside the prebuilt
// riscv-tests binaries). One ELF per group via -DGROUP=<id>; each test
// self-checks and returns 0 on pass, (group * 100 + subcase) on failure.
//
// Groups: 1=I 2=M 3=A 4=F 5=D 6=Zba 7=Zbb 8=Zbs 9=Zca 10=Zfh
#include <stdint.h>

#define CHECK(cond, sub) do { if (!(cond)) return GROUP * 100 + (sub); } while (0)

static uint64_t a_sink;
static double d_sink;

#if GROUP == 1
int main(void) {
  uint64_t r;
  __asm__ volatile("li t0, 40\n\tli t1, 2\n\tadd %0, t0, t1" : "=r"(r));
  CHECK(r == 42, 1);
  __asm__ volatile("li t0, -1\n\taddiw %0, t0, 1" : "=r"(r));
  CHECK((int64_t)r == 0, 2);
  __asm__ volatile("li t0, 0x123456789abcdef0\n\tli t1, 0xfedcba9876543210\n\txor %0, t0, t1" : "=r"(r));
  CHECK(r == 0xECE8ECE0ECE8ECE0ull, 3);
  __asm__ volatile("li t0, 7\n\tslli %0, t0, 60" : "=r"(r));
  CHECK(r == 0x7000000000000000ull, 4);
  __asm__ volatile("li t0, -16\n\tsrai %0, t0, 2" : "=r"(r));
  CHECK((int64_t)r == -4, 5);
  // load/store roundtrip
  static uint64_t buf[2];
  __asm__ volatile("li t0, 0x1122334455667788\n\tsd t0, 0(%1)\n\tld %0, 0(%1)" : "=r"(r) : "r"(buf));
  CHECK(r == 0x1122334455667788ull, 6);
  __asm__ volatile("lw %0, 4(%1)" : "=r"(r) : "r"(buf));
  CHECK(r == 0x11223344ull, 7);
  // branch taken/not-taken
  __asm__ volatile("li t0, 1\n\tli t1, 2\n\tblt t0, t1, 1f\n\tli %0, 0\n\tj 2f\n1:\n\tli %0, 1\n2:" : "=r"(r));
  CHECK(r == 1, 8);
  return 0;
}
#elif GROUP == 2
int main(void) {
  uint64_t r;
  __asm__ volatile("li t0, -6\n\tli t1, 7\n\tmul %0, t0, t1" : "=r"(r));
  CHECK((int64_t)r == -42, 1);
  __asm__ volatile("li t0, -84\n\tli t1, 2\n\tdiv %0, t0, t1" : "=r"(r));
  CHECK((int64_t)r == -42, 2);
  __asm__ volatile("li t0, 100\n\tli t1, 7\n\tremu %0, t0, t1" : "=r"(r));
  CHECK(r == 2, 3);
  __asm__ volatile("li t0, 0x8000000000000000\n\tli t1, 2\n\tmulhu %0, t0, t1" : "=r"(r));
  CHECK(r == 1, 4);
  __asm__ volatile("li t0, -7\n\tli t1, 2\n\tdivw %0, t0, t1" : "=r"(r));
  CHECK((int64_t)r == -3, 5);
  return 0;
}
#elif GROUP == 3
static volatile uint64_t cell;
int main(void) {
  uint64_t r, r2;
  cell = 10;
  __asm__ volatile("la t2, cell\n\tli t1, 5\n\tamoadd.d %0, t1, (t2)\n\tld %1, 0(t2)" : "=r"(r), "=r"(r2));
  CHECK(r == 10 && r2 == 15, 1);
  __asm__ volatile("la t2, cell\n\tamoswap.d %0, zero, (t2)\n\tld %1, 0(t2)" : "=r"(r), "=r"(r2));
  CHECK(r == 15 && r2 == 0, 2);
  // lr/sc success path
  __asm__ volatile("la t2, cell\n\tli t1, 77\n"
                   "1:\n\tlr.d %0, (t2)\n\tsc.d t3, t1, (t2)\n\tbnez t3, 1b\n\tld %1, 0(t2)"
                   : "=r"(r), "=r"(r2));
  CHECK(r2 == 77, 3);
  __asm__ volatile("la t2, cell\n\tli t1, 0xff\n\tamoor.w %0, t1, (t2)" : "=r"(r));
  CHECK((uint32_t)r == 77, 4);
  return 0;
}
#elif GROUP == 4
int main(void) {
  uint32_t bits;
  float f;
  // 1.5f + 2.25f = 3.75f
  __asm__ volatile("li t0, 0x3FC00000\n\tfmv.w.x f8, t0\n\tli t0, 0x40100000\n\tfmv.w.x f9, t0\n\t"
                   "fadd.s f10, f8, f9\n\tfmv.x.w %0, f10" : "=r"(bits));
  CHECK(bits == 0x40700000u, 1);
  // flw/fsw roundtrip of -0.5f
  static const float neg_half = -0.5f;
  __asm__ volatile("flw f8, 0(%1)\n\tfmv.x.w %0, f8" : "=r"(bits) : "r"(&neg_half));
  CHECK(bits == 0xBF000000u, 2);
  f = 2.0f;
  __asm__ volatile("fmul.s f8, %1, %1\n\tfmv.x.w %0, f8" : "=r"(bits) : "f"(f));
  (void)bits;
  // fdiv.s: 7.0 / 2.0 = 3.5
  __asm__ volatile("li t0, 0x40E00000\n\tfmv.w.x f8, t0\n\tli t0, 0x40000000\n\tfmv.w.x f9, t0\n\t"
                   "fdiv.s f10, f8, f9\n\tfmv.x.w %0, f10" : "=r"(bits));
  CHECK(bits == 0x40600000u, 3);
  // fcvt: (int)3.75f == 3
  uint64_t iv;
  __asm__ volatile("li t0, 0x40700000\n\tfmv.w.x f8, t0\n\tfcvt.l.s %0, f8, rtz" : "=r"(iv));
  CHECK(iv == 3, 4);
  return 0;
}
#elif GROUP == 5
int main(void) {
  uint64_t bits;
  // 1.5 + 2.25 = 3.75 in double
  __asm__ volatile("li t0, 0x3FF8000000000000\n\tfmv.d.x f8, t0\n\tli t0, 0x4002000000000000\n\tfmv.d.x f9, t0\n\t"
                   "fadd.d f10, f8, f9\n\tfmv.x.d %0, f10" : "=r"(bits));
  CHECK(bits == 0x400E000000000000ull, 1);
  static const double two = 2.0;
  __asm__ volatile("fld f8, 0(%1)\n\tfsqrt.d f9, f8\n\tfmv.x.d %0, f9" : "=r"(bits) : "r"(&two));
  // sqrt(2) double bits
  CHECK(bits == 0x3FF6A09E667F3BCDull, 2);
  uint64_t iv;
  __asm__ volatile("li t0, 0x400E000000000000\n\tfmv.d.x f8, t0\n\tfcvt.l.d %0, f8, rtz" : "=r"(iv));
  CHECK(iv == 3, 3);
  return 0;
}
#elif GROUP == 6
int main(void) {
  uint64_t r;
  // sh1add: (5 << 1) + 100 = 110
  __asm__ volatile("li t0, 5\n\tli t1, 100\n\tsh1add %0, t0, t1" : "=r"(r));
  CHECK(r == 110, 1);
  __asm__ volatile("li t0, 5\n\tli t1, 100\n\tsh2add %0, t0, t1" : "=r"(r));
  CHECK(r == 120, 2);
  __asm__ volatile("li t0, 5\n\tli t1, 100\n\tsh3add %0, t0, t1" : "=r"(r));
  CHECK(r == 140, 3);
  // add.uw: zero-extend low 32 of t0 (0xFFFFFFFF -> 0xFFFFFFFF) + t1
  __asm__ volatile("li t0, -1\n\tli t1, 1\n\tadd.uw %0, t0, t1" : "=r"(r));
  CHECK(r == 0x100000000ull, 4);
  __asm__ volatile("li t0, 3\n\tli t1, 7\n\tsh1add.uw %0, t0, t1" : "=r"(r));
  CHECK(r == 13, 5);
  return 0;
}
#elif GROUP == 7
int main(void) {
  uint64_t r;
  __asm__ volatile("li t0, 0x1000\n\tclz %0, t0" : "=r"(r));
  CHECK(r == 51, 1);
  __asm__ volatile("li t0, 0x8000\n\tctz %0, t0" : "=r"(r));
  CHECK(r == 15, 2);
  __asm__ volatile("li t0, 0xF0F0\n\tcpop %0, t0" : "=r"(r));
  CHECK(r == 8, 3);
  __asm__ volatile("li t0, -5\n\tli t1, 3\n\tmin %0, t0, t1" : "=r"(r));
  CHECK((int64_t)r == -5, 4);
  __asm__ volatile("li t0, -5\n\tli t1, 3\n\tmaxu %0, t0, t1" : "=r"(r));
  CHECK(r == 0xFFFFFFFFFFFFFFFBull, 5);
  __asm__ volatile("li t0, 0x80\n\tsext.b %0, t0" : "=r"(r));
  CHECK((int64_t)r == -128, 6);
  __asm__ volatile("li t0, 0x8000\n\tsext.h %0, t0" : "=r"(r));
  CHECK((int64_t)r == -32768, 7);
  // rol/ror: rol(0x8000000000000001, 1) = 3
  __asm__ volatile("li t0, 0x8000000000000001\n\tli t1, 1\n\trol %0, t0, t1" : "=r"(r));
  CHECK(r == 3, 8);
  __asm__ volatile("li t0, 3\n\tli t1, 1\n\tror %0, t0, t1" : "=r"(r));
  CHECK(r == 0x8000000000000001ull, 9);
  __asm__ volatile("li t0, 0xFF00FF00FF00FF00\n\tli t1, 0x0F0F0F0F0F0F0F0F\n\tandn %0, t0, t1" : "=r"(r));
  CHECK(r == 0xF000F000F000F000ull, 10);
  __asm__ volatile("li t0, 0x1234\n\tclzw %0, t0" : "=r"(r));
  CHECK(r == 19, 11);
  return 0;
}
#elif GROUP == 8
int main(void) {
  uint64_t r;
  __asm__ volatile("li t0, 0\n\tli t1, 5\n\tbset %0, t0, t1" : "=r"(r));
  CHECK(r == 32, 1);
  __asm__ volatile("li t0, -1\n\tli t1, 5\n\tbclr %0, t0, t1" : "=r"(r));
  CHECK(r == 0xFFFFFFFFFFFFFFDFull, 2);
  __asm__ volatile("li t0, 0\n\tbinvi %0, t0, 63" : "=r"(r));
  CHECK(r == 0x8000000000000000ull, 3);
  __asm__ volatile("li t0, 0x8000000000000000\n\tli t1, 63\n\tbext %0, t0, t1" : "=r"(r));
  CHECK(r == 1, 4);
  __asm__ volatile("li t0, 0x10\n\tbexti %0, t0, 4" : "=r"(r));
  CHECK(r == 1, 5);
  __asm__ volatile("li t0, 0\n\tbseti %0, t0, 0" : "=r"(r));
  CHECK(r == 1, 6);
  return 0;
}
#elif GROUP == 9
// Zca: the inline-asm mnemonics below must assemble to 16-bit encodings
// (verified with llvm-objdump in the build log: c.* instructions shown).
static uint64_t cbuf[2] __attribute__((used));
int main(void) {
  uint64_t r;
  __asm__ volatile("li t0, 5\n\tc.addi t0, 3\n\tmv %0, t0" : "=r"(r));
  CHECK(r == 8, 1);
  // c.sd/c.ld (quadrant 0) only encode registers x8-x15: use s1/s0/a0.
  __asm__ volatile("li s1, 0x1122334455667788\n\tla s0, cbuf\n\tc.sd s1, 0(s0)\n\tc.ld a0, 0(s0)\n\tmv %0, a0" : "=r"(r));
  CHECK(r == 0x1122334455667788ull, 2);
  __asm__ volatile("li t0, 3\n\tli t1, 4\n\tc.add t0, t1\n\tmv %0, t0" : "=r"(r));
  CHECK(r == 7, 3);
  __asm__ volatile("li t0, 9\n\tc.mv %0, t0" : "=r"(r));
  CHECK(r == 9, 4);
  __asm__ volatile("c.li t0, -1\n\tmv %0, t0" : "=r"(r));
  CHECK((int64_t)r == -1, 5);
  __asm__ volatile("li t0, 1\n\tc.slli t0, 10\n\tmv %0, t0" : "=r"(r));
  CHECK(r == 1024, 6);
  return 0;
}
#elif GROUP == 10
int main(void) {
  uint32_t bits;
  // flh/fsh roundtrip + fadd.h: 1.5h + 2.25h = 3.75h
  // hand-checked half bit patterns: 1.5=0x3E00, 2.25=0x4080, 3.75=0x4380.
  static const uint16_t h15 = 0x3E00, h225 = 0x4080;
  static uint16_t hout;
  __asm__ volatile("flh f8, 0(%1)\n\tflh f9, 0(%2)\n\tfadd.h f10, f8, f9\n\tfsh f10, 0(%3)\n\tfmv.x.h %0, f10"
                   : "=r"(bits) : "r"(&h15), "r"(&h225), "r"(&hout));
  CHECK(bits == 0x4380u, 1);
  CHECK(hout == 0x4380u, 2);
  // fcvt.s.h: 1.5h -> 1.5f = 0x3FC00000
  __asm__ volatile("flh f8, 0(%1)\n\tfcvt.s.h f9, f8\n\tfmv.x.w %0, f9" : "=r"(bits) : "r"(&h15));
  CHECK(bits == 0x3FC00000u, 3);
  return 0;
}
#else
#error "GROUP not set"
#endif
