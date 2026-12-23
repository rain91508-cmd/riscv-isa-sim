// xlgpu.cc — Spike extlib for the LGPU Xlgpu shader extension (S2 Part 2).
//
// Single-thread (lane-0) semantics oracle support only: Spike never
// models a warp. Implements the five Xlgpu instructions pinned at
// Mesa-sim milestone S1 and the Xlgpu identity/config/graphics CSRs.
//
// Encodings and CSR addresses are transcribed ONCE from the single
// source of truth, /Local/chenpeng/lgpu/isa/lgpu_isa.py:
//   OP_CUSTOM0 = 0x0B, OP_CUSTOM1 = 0x2B
//   setrecon: custom-0, funct7=0x00 (13-bit offset in bits [24:12], rd=0)
//   setrecon.far: custom-0, funct7=0x04 (18-bit offset: imm[12:0] in
//             bits [24:12], imm[17:13] in bits [11:7]); adopted into
//             the ISA contract 2026-11-29 (spec D-ISA-14)
//   kill:     custom-0, funct7=0x03, funct3=0  -> 0x0600000B
//   endpgm:   custom-0, funct7=0x03, funct3=1  -> 0x0600100B
//   rtwrite:  custom-1, funct7=0x02, funct3=0; rs1 = x-reg holding the
//             RT index, rd-field = first of 4 consecutive x-regs (r,g,b,a)
//   zwrite:   custom-1, funct7=0x02, funct3=1; rd-field = depth x-reg
//   fbfetch:  custom-1, funct7=0x02, funct3=2; rs1 = x-reg holding the
//             attachment selector, rs2 = x-reg holding the sample
//             index, rd-field = first of 4 consecutive x-regs receiving
//             the texel (gates item 5). Decoded and disassembled, but
//             the harness carries no render-target state to fetch
//             from: execution raises illegal-instruction (see
//             do_fbfetch).
//   tex.sample / tex.sample.lod (S3): custom-1 tex group below.
//   stex.sample / stex.sample.lod: custom-1 stex group (tag 0x05),
//             same executed scope as tex, plus the residency
//             writeback at x[base+4] (see the S3 block below).
//   spr.map / spr.map.sync: custom-1 spr window switch group
//             (tag 0x06, Landing 3 -- replaces the retired spr
//             transfer group of the 2026-12-08 pin); spr.push /
//             spr.pop: custom-1 spr push/pop group (tag 0x07),
//             unchanged. Executed below (do_sprmap / do_sprpp).
//   SFU (S5): custom-0, funct7 0x20-0x26 (rcp/rsqrt/sqrt.approx/
//             sin/cos/exp2/log2), funct3=0, rs2=0, rd/rs1 x-regs;
//             algorithms per docs/SFU_Algorithms.md (see the S5
//             block below).
//   CSRs: laneid 0x8C0, tid.x/y/z 0x8C1-0x8C3, wgid 0x8C4-0x8C6
//         (S4: tid/wgid are backed by RW launch-state slots so the
//         harness, acting as the CS launcher, can program the
//         invocation identity before each kernel call; all other
//         identity CSRs stay constant lane-0 values),
//         wgsize 0x8C7-0x8C9, gridsize 0x8CA-0x8CC, warpid 0x8CD,
//         coreid 0x8CE, sliceid 0x8CF, pix.x 0x8D0, pix.y 0x8D1,
//         primid 0x8D2, sampleid 0x8D3, facing 0x8D4, helper 0x8D5,
//         vertexid 0x8D6, instanceid 0x8D7, baseinstance 0x8D8,
//         viewindex 0x8D9, warpwidth 0x8E0,
//         stage 0x8E1, slmsize 0x8E2,
//         samplemaskin 0x8DB, clock.lo 0x8DC, clock.hi 0x8DD,
//         drawid 0x8DE.
//
// Semantics (documented gaps vs the warp ISA in README.md):
//   setrecon: no-op (no divergence in a single thread).
//   kill:     sets a dead flag; later rtwrite/zwrite side effects are
//             suppressed. Data flow continues (deferred-kill shape).
//   endpgm:   returns control to the address in ra (the harness exit
//             path) instead of halting the hart, so the harness can
//             inspect the capture and exit via tohost with a verdict.
//   rtwrite/zwrite/stwrite/smaskwrite capture: if the harness
//             programmed the capture
//             address through the harness-only writable CSR
//             lgpu.capture (0x8F0, NOT part of the ISA CSR map), the
//             record is stored to guest memory there:
//               +0  u32 rtwrite_count   +4  u32 rt index
//               +8  u32 r bits          +12 u32 g bits
//               +16 u32 b bits          +20 u32 a bits
//               +24 u32 zwrite_count    +28 u32 depth bits
//               +32 u32 dead (kill seen)+36 u32 endpgm_count
//               +40 u32 stwrite_count   +44 u32 stencil bits
//               +48 u32 smaskwrite_count +52 u32 word index
//               +56 u32 mask bits
//             A structured line is also printed to stdout either way.

#include "insn_macros.h"
#include "extension.h"
#include "decode_macros.h"
#include "csrs.h"
#include "mmu.h"
#include <cmath>
#include <cstdio>
#include <ctime>
#include <cstring>
#include <cstdint>
#include "trap.h"

namespace {

// Harness-shared capture state (single hart in this milestone).
reg_t g_capture_addr = 0;
reg_t g_interp_base = 0;  // M1: interp launch state (CSR 0x8F5)
bool g_dead = false;

extern uint32_t g_spr_base;

// The SPR window mapping CSR (lgpu.sprmap, 0x8DA; Landing 3):
// read returns the current window base; writes are illegal
// (unlogged_write fails), the mapping changes only through
// spr.map -- the read-only discipline of every Xlgpu CSR here.
class xlgpu_sprmap_csr_t : public csr_t {
 public:
  xlgpu_sprmap_csr_t(processor_t* proc, reg_t addr) : csr_t(proc, addr) {}
  reg_t read() const noexcept override { return g_spr_base; }
 protected:
  bool unlogged_write(const reg_t) noexcept override { return false; }
};

// The shader clock CSRs (lgpu.clock.lo/hi, 0x8DC/0x8DD;
// xlate-smalls): the host monotonic clock in nanoseconds -- the
// same quantity the native JIT's get_time_hook returns
// (os_time_get_nano) and the Mesa shims serve -- read live as
// two 32-bit halves.
class xlgpu_clock_csr_t : public csr_t {
 public:
  xlgpu_clock_csr_t(processor_t* proc, reg_t addr, bool hi)
      : csr_t(proc, addr), hi(hi) {}
  reg_t read() const noexcept override {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint64_t ns = (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    return hi ? (reg_t)(ns >> 32) : (reg_t)(uint32_t)ns;
  }
 protected:
  bool unlogged_write(const reg_t) noexcept override { return false; }
 private:
  const bool hi;
};

class xlgpu_const_csr_t : public csr_t {
 public:
  xlgpu_const_csr_t(processor_t* proc, reg_t addr, reg_t val)
      : csr_t(proc, addr), val(val) {}
  reg_t read() const noexcept override { return val; }
 protected:
  bool unlogged_write(const reg_t) noexcept override { return false; }
 private:
  const reg_t val;
};

class xlgpu_capture_csr_t : public csr_t {
 public:
  xlgpu_capture_csr_t(processor_t* proc, reg_t addr) : csr_t(proc, addr) {}
  reg_t read() const noexcept override { return g_capture_addr; }
 protected:
  bool unlogged_write(const reg_t val) noexcept override {
    g_capture_addr = val;
    return true;
  }
};

void capture_store(processor_t* p, uint32_t off, uint32_t val) {
  if (g_capture_addr)
    p->get_mmu()->store<uint32_t>(g_capture_addr + off, val);
}

uint32_t capture_load(processor_t* p, uint32_t off) {
  return g_capture_addr ? p->get_mmu()->load<uint32_t>(g_capture_addr + off) : 0;
}

reg_t do_setrecon(processor_t* p, insn_t, reg_t pc) {
  return pc + 4;  // no-op: single thread never diverges
}

reg_t do_kill(processor_t* p, insn_t, reg_t pc) {
  g_dead = true;
  capture_store(p, 32, 1);
  fprintf(stdout, "XLgpu kill\n");
  return pc + 4;
}

reg_t do_endpgm(processor_t* p, insn_t, reg_t pc) {
  capture_store(p, 36, capture_load(p, 36) + 1);
  fprintf(stdout, "XLgpu endpgm\n");
  // Hand control back to the harness via ra (see header comment).
  return p->get_state()->XPR[X_RA];
}

reg_t do_rtwrite(processor_t* p, insn_t insn, reg_t pc) {
  uint32_t rt = (uint32_t)p->get_state()->XPR[insn.rs1()];
  unsigned fb = insn.rd();
  uint32_t bits[4];
  for (int i = 0; i < 4; i++)
    bits[i] = (uint32_t)p->get_state()->XPR[fb + i];
  fprintf(stdout, "XLgpu rtwrite rt=%u r=0x%08x g=0x%08x b=0x%08x a=0x%08x%s\n",
          rt, bits[0], bits[1], bits[2], bits[3], g_dead ? " (dead, suppressed)" : "");
  if (!g_dead) {
    capture_store(p, 0, capture_load(p, 0) + 1);
    capture_store(p, 4, rt);
    for (int i = 0; i < 4; i++) capture_store(p, 8 + 4 * i, bits[i]);
  }
  return pc + 4;
}


// ---------------------------------------------------------------------------
// M1: interp (custom-1, funct7=0x01) — ported op-for-op from the Mesa
// interpreter's interp evaluation (lp_lgpu_interp.c): attr[4:0] in
// bits [19:15], attr[7:5] in bits [14:12], mode in bits [24:20],
// destination x-register in rd. Launch state is published by the
// harness through CSR 0x8F5 (g_interp_base): guest address of
//   { u32 pix_x, pix_y; f32 a0[8], dadx[8], dady[8];
//     f32 w_a0, w_dadx, w_dady; u32 channels, reserved }
// Evaluation: v = fmaf(dadx, px, a0); v = fmaf(dady, py, v); unless
// NOPERSPECTIVE, v *= 1/w with w from the same form and an exact
// divide; FLAT takes a0. An out-of-range attr or a missing launch
// state raises illegal-instruction. EXPLICIT (mode bit 0x10,
// xlate B-INTERPIDX) is accepted and evaluated at the base point:
// this model's launch state carries no sample-position table or
// center displacement (the same documented fidelity as the
// CENTROID / AT_SAMPLE bits, which are likewise not displaced
// here); EXPLICIT with CENTROID is an undefined combination and
// raises illegal-instruction, as in the interpreters.
struct interp_launch {
  uint32_t pix_x, pix_y;
  float a0[8], dadx[8], dady[8];
  float w_a0, w_dadx, w_dady;
  uint32_t channels, reserved;
};

reg_t do_interp(processor_t* p, insn_t insn, reg_t pc) {
  if (!g_interp_base) throw trap_illegal_instruction(insn.bits());
  interp_launch st;
  uint32_t* raw = reinterpret_cast<uint32_t*>(&st);
  for (size_t i = 0; i < sizeof(st) / 4; i++)
    raw[i] = p->get_mmu()->load<uint32_t>(g_interp_base + 4 * i);
  const uint32_t bits = insn.bits();
  const unsigned attr = ((bits >> 15) & 0x1F) | (((bits >> 12) & 0x7) << 5);
  const unsigned mode = (bits >> 20) & 0x1F;
  if (((mode & 0x10) && (mode & 0x04)) || attr >= st.channels)
    throw trap_illegal_instruction(insn.bits());
  float v;
  if (mode & 0x02) {  // LGPU_INTERP_MODE_FLAT
    v = st.a0[attr];
  } else {
    const float px = (float)st.pix_x;
    const float py = (float)st.pix_y;
    v = std::fmaf(st.dadx[attr], px, st.a0[attr]);
    v = std::fmaf(st.dady[attr], py, v);
    if (!(mode & 0x01)) {  // !LGPU_INTERP_MODE_NOPERSPECTIVE
      float wv = std::fmaf(st.w_dadx, px, st.w_a0);
      wv = std::fmaf(st.w_dady, py, wv);
      v = v * (1.0f / wv);
    }
  }
  uint32_t out;
  std::memcpy(&out, &v, 4);
  p->get_state()->XPR.write(insn.rd(), (reg_t)(int32_t)out);
  return pc + 4;
}

reg_t do_zwrite(processor_t* p, insn_t insn, reg_t pc) {
  uint32_t bits = (uint32_t)p->get_state()->XPR[insn.rd()];
  fprintf(stdout, "XLgpu zwrite depth=0x%08x%s\n", bits, g_dead ? " (dead, suppressed)" : "");
  if (!g_dead) {
    capture_store(p, 24, capture_load(p, 24) + 1);
    capture_store(p, 28, bits);
  }
  return pc + 4;
}

reg_t do_stwrite(processor_t* p, insn_t insn, reg_t pc) {
  uint32_t bits = (uint32_t)p->get_state()->XPR[insn.rd()] & 0xFFu;
  fprintf(stdout, "XLgpu stwrite stencil=0x%08x%s\n", bits, g_dead ? " (dead, suppressed)" : "");
  if (!g_dead) {
    capture_store(p, 40, capture_load(p, 40) + 1);
    capture_store(p, 44, bits);
  }
  return pc + 4;
}

reg_t do_smaskwrite(processor_t* p, insn_t insn, reg_t pc) {
  uint32_t idx = (uint32_t)p->get_state()->XPR[insn.rs1()];
  uint32_t bits = (uint32_t)p->get_state()->XPR[insn.rd()];
  fprintf(stdout, "XLgpu smaskwrite word=%u mask=0x%08x%s\n", idx, bits, g_dead ? " (dead, suppressed)" : "");
  if (!g_dead) {
    capture_store(p, 48, capture_load(p, 48) + 1);
    capture_store(p, 52, idx);
    capture_store(p, 56, bits);
  }
  return pc + 4;
}

reg_t do_fbfetch(processor_t* p, insn_t insn, reg_t pc) {
  (void)p; (void)pc;
  // Framebuffer fetch (gates item 5): the fetch is serviced from
  // the draw's render-target state, which this harness does not
  // model (rtwrite/zwrite above are capture-only). The encoding is
  // pinned and decoded so a program containing it is recognized;
  // executing it here raises illegal-instruction, the same
  // treatment as a tex op with no launch state.
  throw trap_illegal_instruction(insn.bits());
}

// ---------------------------------------------------------------------------
// S3: tex.sample / tex.sample.lod (custom-1 tex group, funct7&0x1F == 0x03;
// funct3 0 = sample, 1 = sample.lod; all other funct3 -> illegal).
// Encodings/descriptor layouts transcribed from lgpu_isa.py (see header).
//
// Launch state (harness-only RW CSRs, NOT ISA CSRs; same pattern as the
// 0x8F0 capture CSR): the harness publishes the resident descriptor
// tables before executing tex ops:
//   0x8F1 lgpu.imgtab_base    0x8F2 lgpu.imgtab_bytes
//   0x8F3 lgpu.samptab_base   0x8F4 lgpu.samptab_bytes
// Handles are byte offsets into these tables (D-ISA-13): image handle
// must be 32-aligned with handle+32 <= imgtab_bytes for level 0 (and
// handle + l*32 + 32 <= imgtab_bytes for level l); sampler handle must
// be 16-aligned with handle+16 <= samptab_bytes. Violations, unsupported
// format/target/wrap/filter/compare, and out-of-scope funct3 all raise
// illegal-instruction.
//
// Sampling math (this extlib is the standalone oracle): 2D only,
// R8G8B8A8_UNORM only, wrap REPEAT / CLAMP_TO_EDGE only, float32
// throughout, mirroring gallium's lp_bld_sample_soa.c expression order:
//   NEAREST REPEAT (POT): i = floor(u*size) & (size-1)
//   NEAREST CLAMP_TO_EDGE: i = clamp(itrunc(u*size), 0, size-1)
//   LINEAR REPEAT (POT): x = u*size - 0.5; i0 = floor(x); w = x - i0;
//                        i0,i0+1 wrapped with & (size-1)
//   LINEAR CLAMP_TO_EDGE: x = min(u*size, size); x -= 0.5; x = max(x,0);
//                        i0 = floor(x); w = x - i0; i1 = min(i0+1, size-1)
//   lerp(w, a, b) = fmaf(w, b - a, a)   (gallium lp_build_lerp on floats
//                        is lp_build_mad == fmuladd, lp_bld_arit.c)
//   bilinear = lerp(wy, lerp(wx, c00, c01), lerp(wx, c10, c11))
//   texel value = byte / 255.0f (float32 divide)
// LOD: tex.sample uses lod = 0 exactly (single-thread harness
// convention: no quad derivatives exist; no bias/clamp applied).
// tex.sample.lod: lod = x[base+4] + lod_bias (f32), clamped to
// [min_lod_x16/16, max_lod_x16/16]. Level/filter selection:
//   lod <= 0 -> level 0 with mag_filter.
//   mip NONE -> level 0 (min_filter when lod > 0).
//   mip NEAREST -> level = clamp(floor(lod + 0.5), 0, levels-1),
//                  min_filter.
//   mip LINEAR -> lod clamped to levels-1; levels floor/ceil sampled
//                  with min_filter and blended lerp(frac, c0, c1).
//
// stex group (tag 0x05, funct3 mirroring tex): per-form scope
// mirrors tex exactly -- sample / sample.lod execute through the
// same path; sample.bias / gather / fetch / load (and the reserved
// funct3 6/7) trap, as their tex counterparts do. Every executed
// stex form additionally writes the per-lane residency code to
// x[base+4] after its inputs are consumed (for sample.lod the
// write overwrites the lod input slot). This model's descriptor
// model carries no residency bitmap, so no resource it can
// describe is sparse: the residency written is the resident
// constant 1 (nonzero = resident, per the pin; the all-resident
// convention -- the native lvp path substitutes all-resident when
// no residency value is produced, and the sim's wrapper writes
// i32 1 for entries with no bitmap). Truthful residency for a
// genuinely sparse resource would need a bitmap in the descriptor
// model; that is a stated boundary, not modeled here.
// ---------------------------------------------------------------------------

// S4 CS launch identity: the values the tid.x/y/z (0x8C1-0x8C3) and
// wgid.x/y/z (0x8C4-0x8C6) CSRs return. The harness writes them before
// each kernel invocation (gid = wgid.x * wgsize.x + tid.x in the
// kernel's own arithmetic); they reset to lane-0 / workgroup-0.
reg_t g_tid_x = 0, g_tid_y = 0, g_tid_z = 0;
reg_t g_wgid_x = 0, g_wgid_y = 0, g_wgid_z = 0;
reg_t g_samplemaskin = 0;  // FS launch state (CSR 0x8DB, xlate-smalls)
reg_t g_drawid = 0;  // VS launch state (CSR 0x8DE, Landing 2)

reg_t g_imgtab_base = 0, g_imgtab_bytes = 0;
reg_t g_samptab_base = 0, g_samptab_bytes = 0;

// SPR file (Landing 2): 256 registers of 32 bits, organized as
// 32 banks of 8 slots (docs/LGPU_SPR_RV32_Design.md section
// 1.1), plus the per-bank outstanding-operation bits (section
// 1.4). This model is a single-thread scalar oracle: the SPR
// state is one lane's worth, and tex execution is synchronous,
// so a busy bit is set for the duration of a tex op and always
// clear again at an instruction boundary -- the sync switch
// form's wait is the "operation completed" outcome by
// construction, exactly as in the Mesa interpreters.
// Landing 3 adds the window mapping state: g_spr_base is the
// base bank of the 3-bank window backing x8..x31 (CSR
// lgpu.sprmap, 0x8DA; reset 0). g_spr[] stays the canonical
// storage; XPR[8..31] is the window's cache, reconciled by the
// spr_flush_window / spr_load_window / spr_sync_bank helpers.
uint32_t g_spr[256];
uint32_t g_spr_busy = 0;
uint32_t g_spr_base = 0;

class xlgpu_rw_csr_t : public csr_t {
 public:
  xlgpu_rw_csr_t(processor_t* proc, reg_t addr, reg_t* slot)
      : csr_t(proc, addr), slot(slot) {}
  reg_t read() const noexcept override { return *slot; }
 protected:
  bool unlogged_write(const reg_t val) noexcept override {
    *slot = val;
    return true;
  }
 private:
  reg_t* slot;
};

[[noreturn]] void tex_illegal(insn_t insn) {
  throw trap_illegal_instruction(insn.bits());
}

struct img_desc_t {
  uint64_t base_va;
  uint32_t row_stride, img_stride, width, height, depth;
  uint8_t format, target, tiling, levels;
  // Sample count (grill item 4, ruled 2026-12-14, folded into
  // Landing 3 as a Spike-only item): the D-ISA-13 byte record
  // carries no sample count, so the field is populated at the
  // fill site below with this model's invariant -- every image
  // this model can sample is single-sample (its tex scope is
  // 2D non-MS), the same value the block checker's reference
  // decoder carries (tex_refd.c nr_samples = 1). The block
  // model's descriptor is NOT widened under this ruling.
  uint32_t samples;
};

struct samp_desc_t {
  uint8_t wrap_s, wrap_t, wrap_r, min_filter, mag_filter, mip_filter;
  uint8_t compare_func, max_aniso;
  float lod_bias;
  uint8_t min_lod_x16, max_lod_x16;
};

img_desc_t tex_read_img_desc(processor_t* p, insn_t insn, reg_t handle,
                             uint32_t level) {
  uint64_t off = (uint64_t)handle + (uint64_t)level * 32;
  if ((handle & 31) != 0 || off + 32 > g_imgtab_bytes) tex_illegal(insn);
  reg_t a = g_imgtab_base + off;
  auto* mmu = p->get_mmu();
  img_desc_t d;
  d.base_va = mmu->load<uint64_t>(a + 0);
  d.row_stride = mmu->load<uint32_t>(a + 8);
  d.img_stride = mmu->load<uint32_t>(a + 12);
  d.width = mmu->load<uint32_t>(a + 16);
  d.height = mmu->load<uint32_t>(a + 20);
  d.depth = mmu->load<uint32_t>(a + 24);
  d.format = mmu->load<uint8_t>(a + 28);
  d.target = mmu->load<uint8_t>(a + 29);
  d.tiling = mmu->load<uint8_t>(a + 30);
  d.levels = mmu->load<uint8_t>(a + 31);
  d.samples = 1;  // see the img_desc_t comment (grill item 4)
  return d;
}

float tex_fetch_chan(processor_t* p, const img_desc_t& d, int x, int y,
                     int chan) {
  reg_t a = d.base_va + (reg_t)y * d.row_stride + (reg_t)x * 4 + chan;
  uint8_t byte = p->get_mmu()->load<uint8_t>(a);
  return (float)byte / 255.0f;
}

int tex_wrap_nearest(float u, uint32_t size, uint8_t wrap) {
  float scaled = u * (float)size;
  if (wrap == 0) {  // REPEAT (POT path; sizes here are powers of two)
    int i = (int)floorf(scaled);
    int m = (int)size;
    return ((i % m) + m) % m;
  }
  // CLAMP_TO_EDGE: itrunc then clamp to [0, size-1] (gallium).
  int i = (int)scaled;
  if (i < 0) i = 0;
  if (i > (int)size - 1) i = (int)size - 1;
  return i;
}

void tex_linear_axis(float u, uint32_t size, uint8_t wrap, int& i0, int& i1,
                     float& w) {
  float sizef = (float)size;
  if (wrap == 0) {  // REPEAT (POT)
    float x = u * sizef - 0.5f;
    int i = (int)floorf(x);
    w = x - (float)i;
    int m = (int)size;
    i0 = ((i % m) + m) % m;
    i1 = (((i + 1) % m) + m) % m;
  } else {  // CLAMP_TO_EDGE (gallium order)
    float x = u * sizef;
    x = fminf(x, sizef);
    x = x - 0.5f;
    x = fmaxf(x, 0.0f);
    int i = (int)floorf(x);
    w = x - (float)i;
    i0 = i;
    i1 = i + 1;
    if (i1 > (int)size - 1) i1 = (int)size - 1;
  }
}

float tex_lerp(float w, float a, float b) { return fmaf(w, b - a, a); }

// Sample one mip level of the image with the given filter (0/1).
void tex_sample_level(processor_t* p, insn_t insn, reg_t handle,
                      uint32_t level, uint8_t filter, uint8_t wrap_s,
                      uint8_t wrap_t, float u, float v, float out[4]) {
  img_desc_t d = tex_read_img_desc(p, insn, handle, level);
  if (d.format != 1 || d.target != 2 || d.tiling != 0 || d.width == 0 ||
      d.height == 0)
    tex_illegal(insn);
  if (filter == 0) {  // NEAREST
    int x = tex_wrap_nearest(u, d.width, wrap_s);
    int y = tex_wrap_nearest(v, d.height, wrap_t);
    for (int c = 0; c < 4; c++) out[c] = tex_fetch_chan(p, d, x, y, c);
  } else {  // LINEAR (bilinear)
    int x0, x1, y0, y1;
    float wx, wy;
    tex_linear_axis(u, d.width, wrap_s, x0, x1, wx);
    tex_linear_axis(v, d.height, wrap_t, y0, y1, wy);
    for (int c = 0; c < 4; c++) {
      float c00 = tex_fetch_chan(p, d, x0, y0, c);
      float c01 = tex_fetch_chan(p, d, x1, y0, c);
      float c10 = tex_fetch_chan(p, d, x0, y1, c);
      float c11 = tex_fetch_chan(p, d, x1, y1, c);
      float top = tex_lerp(wx, c00, c01);
      float bot = tex_lerp(wx, c10, c11);
      out[c] = tex_lerp(wy, top, bot);
    }
  }
}

// iatom group (pinned 2026-12-07): funct7 low-5 tag 0x04 on
// custom-1, beside tex. This model does not execute image atomics
// (its tex scope is sample/sample.lod; even tex.load/store trap)
// — the handler exists so the group decodes to a deliberate
// illegal instruction, never to another group's handler.
reg_t do_iatom(processor_t* p, insn_t insn, reg_t pc) {
  (void)p; (void)pc;
  tex_illegal(insn);
}

// Landing 3 window discipline (swap-on-switch): g_spr[] is
// the canonical SPR storage and XPR[8..31] is the mapped
// window's cache. Flush before every centralized g_spr read
// path (tex source reads, spr.push), reload or sync after
// every g_spr write path (tex destination writes, spr.pop),
// and flush + load across a switch. Ordinary instructions
// only ever touch XPR, so between flush points the cache is
// the value of the mapped banks and g_spr is the value of
// every other bank.
static void spr_flush_window(processor_t* p) {
  for (unsigned i = 0; i < 24; i++)
    g_spr[g_spr_base * 8 + i] = (uint32_t)p->get_state()->XPR[8 + i];
}
static void spr_load_window(processor_t* p) {
  for (unsigned i = 0; i < 24; i++)
    p->get_state()->XPR.write(8 + i,
                              (reg_t)(int32_t)g_spr[g_spr_base * 8 + i]);
}
static void spr_sync_bank(processor_t* p, unsigned bank) {
  if (bank < g_spr_base || bank > g_spr_base + 2) return;
  for (unsigned s = 0; s < 8; s++)
    p->get_state()->XPR.write(8 + (bank - g_spr_base) * 8 + s,
                              (reg_t)(int32_t)g_spr[bank * 8 + s]);
}

// spr window switch group (Landing 3): funct7 low-5 tag 0x06
// on custom-1 -- spr.map / spr.map.sync, replacing the retired
// spr transfer group (the 2026-12-08 pin's spr.st / spr.ld
// forms are gone; a Landing-2 transfer word decodes here as
// a switch whose base is the old word's bank field). The rs1
// field names the target base bank (0..29; 30/31 are illegal
// -- the triple base..base+2 must fit the 32 banks). aux bit0
// is the wait form (grill item 2, ruled 2026-12-14: the switch
// stalls until the target banks are idle; execution here is
// synchronous, so the wait finds them idle by construction,
// and the busy bits are cleared for parity with the retired
// sync transfer). aux bit1 is the divergent-context marker,
// translator elimination-pass metadata, ignored here. A wait
// switch to the current base is a pure wait. The switch
// itself: flush the old window, set the base, load the new
// window; CSR lgpu.sprmap reads the base back.
reg_t do_sprmap(processor_t* p, insn_t insn, reg_t pc) {
  uint32_t funct7 = (insn.bits() >> 25) & 0x7F;
  const unsigned aux = funct7 >> 5;
  const unsigned base = insn.rs1();
  if (base > 29) tex_illegal(insn);
  if (aux & 1)  // wait form: stall until the target triple is idle
    for (unsigned b = base; b < base + 3; b++)
      g_spr_busy &= ~(1u << b);
  spr_flush_window(p);
  g_spr_base = base;
  spr_load_window(p);
  return pc + 4;
}

// spr push/pop group (pinned 2026-12-08): funct7 low-5 tag 0x07
// on custom-1 -- bulk save/restore of SPR banks to and from the
// per-lane stack. Executed since Landing 2 (design section
// 1.5): funct3 0 = push, 1 = pop; aux = banks-1 (0 = one bank,
// 1 = two consecutive banks; 2/3 reserved); the rs1 field names
// the first bank and the rs2/rd fields are 0. The banks move
// through the ordinary stack (x2): push decrements the pointer
// by 32 bytes per bank and stores the banks in slot order
// starting at the new pointer; pop is the exact inverse. This
// model is a single thread: every lane participates.
reg_t do_sprpp(processor_t* p, insn_t insn, reg_t pc) {
  uint32_t funct7 = (insn.bits() >> 25) & 0x7F;
  const unsigned aux = funct7 >> 5;
  const unsigned bank = insn.rs1();
  if (insn.funct3() > 1 || aux > 1 || insn.rd() != 0 ||
      insn.rs2() != 0 || bank + aux + 1 > 32)
    tex_illegal(insn);
  // Landing 3: push reads canonical g_spr and pop overwrites
  // it; reconcile the window cache on both sides.
  spr_flush_window(p);
  const unsigned nbanks = aux + 1;
  auto* mmu = p->get_mmu();
  reg_t sp = p->get_state()->XPR[2];
  if (insn.funct3() == 0) {  // push
    sp -= 32 * nbanks;
    reg_t addr = sp;
    for (unsigned b = 0; b < nbanks; b++)
      for (unsigned s = 0; s < 8; s++, addr += 4)
        mmu->store<uint32_t>(addr, g_spr[(bank + b) * 8 + s]);
    p->get_state()->XPR.write(2, sp);
  } else {  // pop
    reg_t addr = sp;
    for (unsigned b = 0; b < nbanks; b++)
      for (unsigned s = 0; s < 8; s++, addr += 4)
        g_spr[(bank + b) * 8 + s] = mmu->load<uint32_t>(addr);
    p->get_state()->XPR.write(2, sp + 32 * nbanks);
  }
  spr_load_window(p);
  return pc + 4;
}

// Descriptor-query group (Landing 2): funct7 = 0x08 on custom-1
// -- the size/levels/samples query that left the tex group under
// ruling 7(c) (docs/LGPU_SPR_RV32_Design.md section 2.2).
// Register result by construction: rd names the result register
// (the packed pair base for size), rs1 the image-handle
// register, rs2 the lod register (size only); aux must be 0.
// size packs width | height<<16 into rd and depth | levels<<16
// into rd+1, levels writes the level count, samples the sample
// count from the descriptor record's samples field (grill
// item 4, ruled 2026-12-14: the record carries the count; see
// img_desc_t). lodq (B-LODQ, funct3 3) is textureQueryLod:
// rs2 is the source SPR bank of staged coordinates, the sampler
// handle rides x7, and the (clamped, computed) lod pair lands
// at rd/rd+1. This model is a single thread with no quad, so
// the implicit derivative is the documented single-thread
// convention of tex.sample (lod 0 before the sampler bias and
// clamps, descriptor x16 precision); funct3 4..7 are reserved
// and trap.
reg_t do_dquery(processor_t* p, insn_t insn, reg_t pc) {
  uint32_t funct7 = (insn.bits() >> 25) & 0x7F;
  if (funct7 != 0x08) tex_illegal(insn);
  const uint32_t funct3 = insn.funct3();
  if (funct3 > 3) tex_illegal(insn);
  if (g_imgtab_bytes == 0) tex_illegal(insn);
  reg_t handle = p->get_state()->XPR[insn.rs1()];
  img_desc_t d0 = tex_read_img_desc(p, insn, handle, 0);
  const unsigned rd = insn.rd();
  if (funct3 == 1) {  // levels
    p->get_state()->XPR.write(rd, (reg_t)d0.levels);
  } else if (funct3 == 0) {  // size
    if (rd + 1 > 31) tex_illegal(insn);
    reg_t level = p->get_state()->XPR[insn.rs2()];
    uint64_t result = 0;
    if (level < d0.levels) {
      img_desc_t e = tex_read_img_desc(p, insn, handle,
                                       (uint32_t)level);
      result = (uint64_t)(e.width & 0xFFFF) |
               ((uint64_t)(e.height & 0xFFFF) << 16) |
               ((uint64_t)(e.depth & 0xFFFF) << 32) |
               ((uint64_t)d0.levels << 48);
    }
    p->get_state()->XPR.write(rd, (reg_t)(uint32_t)result);
    p->get_state()->XPR.write(rd + 1, (reg_t)(uint32_t)(result >> 32));
  } else if (funct3 == 2) {  // samples
    p->get_state()->XPR.write(rd, (reg_t)d0.samples);
  } else {  // lodq
    if (rd + 1 > 31) tex_illegal(insn);
    if (g_samptab_bytes == 0) tex_illegal(insn);
    reg_t samp_handle = p->get_state()->XPR[7];
    if ((samp_handle & 15) != 0 || samp_handle + 16 > g_samptab_bytes)
      tex_illegal(insn);
    auto* mmu = p->get_mmu();
    reg_t sa = g_samptab_base + samp_handle;
    samp_desc_t s;
    s.wrap_s = mmu->load<uint8_t>(sa + 0);
    s.wrap_t = mmu->load<uint8_t>(sa + 1);
    s.wrap_r = mmu->load<uint8_t>(sa + 2);
    s.min_filter = mmu->load<uint8_t>(sa + 3);
    s.mag_filter = mmu->load<uint8_t>(sa + 4);
    s.mip_filter = mmu->load<uint8_t>(sa + 5);
    s.compare_func = mmu->load<uint8_t>(sa + 6);
    s.max_aniso = mmu->load<uint8_t>(sa + 7);
    uint32_t bias_bits = mmu->load<uint32_t>(sa + 8);
    memcpy(&s.lod_bias, &bias_bits, 4);
    s.min_lod_x16 = mmu->load<uint8_t>(sa + 12);
    s.max_lod_x16 = mmu->load<uint8_t>(sa + 13);
    if (s.compare_func != 0) tex_illegal(insn);
    if (s.min_filter > 1 || s.mag_filter > 1 || s.mip_filter > 2)
      tex_illegal(insn);
    if (d0.levels == 0) tex_illegal(insn);
    spr_flush_window(p);
    // Computed lod: the single-thread implicit-lod convention
    // (0) plus the sampler lod bias, as in the selector.
    float computed = s.lod_bias;
    float lod = computed;
    float lo = (float)s.min_lod_x16 / 16.0f;
    float hi = (float)s.max_lod_x16 / 16.0f;
    // apply_max_lod / apply_min_lod static-state conditions.
    if (s.mip_filter != 2 || s.min_filter != s.mag_filter) {
      if (lo != hi) {
        if (hi < 15.0f && lod > hi) lod = hi;
        if (lo > 0.0f && lod < lo) lod = lo;
      }
    }
    float clamped;
    if (s.mip_filter == 2) {  // NONE
      clamped = 0.0f;
    } else {
      if (s.mip_filter == 0)  // NEAREST: round to nearest even
        lod = nearbyintf(lod);
      float last = (float)(d0.levels - 1);
      clamped = lod;
      if (clamped > last) clamped = last;
      if (clamped < 0.0f) clamped = 0.0f;
    }
    uint32_t clo_bits, comp_bits;
    memcpy(&clo_bits, &clamped, 4);
    memcpy(&comp_bits, &computed, 4);
    p->get_state()->XPR.write(rd, (reg_t)clo_bits);
    p->get_state()->XPR.write(rd + 1, (reg_t)comp_bits);
  }
  return pc + 4;
}

// Residency code written by executed stex forms: nonzero =
// resident (the pin); 1 is the all-resident constant this model
// writes, having no residency bitmap in its descriptor model
// (see the S3 block comment).
constexpr uint32_t kResidentCode = 1u;

// Shared execution for tex.sample / tex.sample.lod and their
// stex counterparts: identical sampling; the stex forms
// (sparse=true) validate against the stex group tag and add
// the residency writeback at destination bank slot 4. Landing
// 2 bank model: the rd field is the destination SPR bank and
// the rs2 field the source SPR bank; the sampler handle rides
// the fixed staging register x7 (t2) -- a translator convention
// in Landing 2, pinned architecturally by grill item 3 (user
// ruling, 2026-12-14, folded into Landing 3). This
// model's scope is 2D targets, whose layouts never cross slot
// 7 (u, v, lod at source slots 0, 1, 2). The aux source flag
// is accepted (it asserts a two-bank layout the reads below
// never reach). Aux bit 1 is the min-lod-staged flag for
// these sampled forms (user ruling, 2026-12-14; it was the
// destination-second-bank flag, a case that cannot occur for
// tex, every result being <= 5 slots in the one destination
// bank): when set, the min-lod operand is staged at the slot
// after the lod position (slot 2 for sample, slot 3 for
// sample.lod -- this model stages no comparator) and raises
// the lod's floor, applied after the sampler-state clamp,
// mirroring gallivm's lod selector. The destination bank's
// busy bit is set for the duration of the op (synchronous
// execution).
reg_t tex_sample_exec(processor_t* p, insn_t insn, reg_t pc, bool sparse) {
  uint32_t funct3 = insn.funct3();
  uint32_t funct7 = (insn.bits() >> 25) & 0x7F;
  if ((funct7 & 0x1F) != (sparse ? 0x05u : 0x03u))
    tex_illegal(insn);
  const bool minlod_staged = ((funct7 >> 5) & 2) != 0;
  if (funct3 != 0 && funct3 != 1) tex_illegal(insn);  // S3 scope only
  unsigned dbank = insn.rd();
  unsigned sbank = insn.rs2();
  if (g_imgtab_bytes == 0 || g_samptab_bytes == 0) tex_illegal(insn);
  g_spr_busy |= 1u << dbank;

  reg_t img_handle = p->get_state()->XPR[insn.rs1()];
  reg_t samp_handle = p->get_state()->XPR[7];

  // Sampler descriptor (D-ISA-13 bounds/alignment).
  if ((samp_handle & 15) != 0 || samp_handle + 16 > g_samptab_bytes)
    tex_illegal(insn);
  auto* mmu = p->get_mmu();
  reg_t sa = g_samptab_base + samp_handle;
  samp_desc_t s;
  s.wrap_s = mmu->load<uint8_t>(sa + 0);
  s.wrap_t = mmu->load<uint8_t>(sa + 1);
  s.wrap_r = mmu->load<uint8_t>(sa + 2);
  s.min_filter = mmu->load<uint8_t>(sa + 3);
  s.mag_filter = mmu->load<uint8_t>(sa + 4);
  s.mip_filter = mmu->load<uint8_t>(sa + 5);
  s.compare_func = mmu->load<uint8_t>(sa + 6);
  s.max_aniso = mmu->load<uint8_t>(sa + 7);
  uint32_t bias_bits = mmu->load<uint32_t>(sa + 8);
  memcpy(&s.lod_bias, &bias_bits, 4);
  s.min_lod_x16 = mmu->load<uint8_t>(sa + 12);
  s.max_lod_x16 = mmu->load<uint8_t>(sa + 13);
  if (s.compare_func != 0) tex_illegal(insn);
  if ((s.wrap_s != 0 && s.wrap_s != 2) || (s.wrap_t != 0 && s.wrap_t != 2))
    tex_illegal(insn);
  if (s.min_filter > 1 || s.mag_filter > 1 || s.mip_filter > 2)
    tex_illegal(insn);

  // Level-0 descriptor gives the level count (bounds-checked inside).
  img_desc_t d0 = tex_read_img_desc(p, insn, img_handle, 0);
  if (d0.format != 1 || d0.target != 2 || d0.tiling != 0) tex_illegal(insn);
  if (d0.levels == 0) tex_illegal(insn);
  int levels = d0.levels;

  // Landing 3: the window cache may hold newer source-bank
  // values than g_spr; flush before the canonical reads below.
  spr_flush_window(p);

  // Read the source bank's slots BEFORE writing results:
  // u/v at slots 0/1, the lod at slot 2 (the packed position
  // after the two spatial coordinates, slot table section 2);
  // the min-lod operand, when the aux flag stages it, at slot
  // 2 for sample (whose lod is the 0 convention) or slot 3
  // for sample.lod.
  uint32_t u_bits = g_spr[sbank * 8 + 0];
  uint32_t v_bits = g_spr[sbank * 8 + 1];
  uint32_t lod_bits_in = g_spr[sbank * 8 + 2];
  float u, v, lod_in;
  memcpy(&u, &u_bits, 4);
  memcpy(&v, &v_bits, 4);
  memcpy(&lod_in, &lod_bits_in, 4);

  float lod;
  if (funct3 == 0) {
    lod = 0.0f;  // documented single-thread convention (see block header)
  } else {
    lod = lod_in + s.lod_bias;
    float lo = (float)s.min_lod_x16 / 16.0f;
    float hi = (float)s.max_lod_x16 / 16.0f;
    if (lod < lo) lod = lo;
    if (lod > hi) lod = hi;
  }
  if (minlod_staged) {
    uint32_t ml_bits = g_spr[sbank * 8 + (funct3 == 0 ? 2 : 3)];
    float min_lod;
    memcpy(&min_lod, &ml_bits, 4);
    if (lod < min_lod) lod = min_lod;
  }

  float out[4];
  if (lod <= 0.0f) {
    tex_sample_level(p, insn, img_handle, 0, s.mag_filter, s.wrap_s, s.wrap_t,
                     u, v, out);
  } else if (s.mip_filter == 2) {  // NONE
    tex_sample_level(p, insn, img_handle, 0, s.min_filter, s.wrap_s, s.wrap_t,
                     u, v, out);
  } else if (s.mip_filter == 0) {  // NEAREST mip
    int lvl = (int)floorf(lod + 0.5f);
    if (lvl < 0) lvl = 0;
    if (lvl > levels - 1) lvl = levels - 1;
    tex_sample_level(p, insn, img_handle, (uint32_t)lvl, s.min_filter,
                     s.wrap_s, s.wrap_t, u, v, out);
  } else {  // LINEAR mip (trilinear)
    float lc = lod;
    float maxl = (float)(levels - 1);
    if (lc > maxl) lc = maxl;
    int l0 = (int)floorf(lc);
    float frac = lc - (float)l0;
    int l1 = l0 + 1;
    if (l1 > levels - 1) l1 = levels - 1;
    float c0[4], c1[4];
    tex_sample_level(p, insn, img_handle, (uint32_t)l0, s.min_filter,
                     s.wrap_s, s.wrap_t, u, v, c0);
    tex_sample_level(p, insn, img_handle, (uint32_t)l1, s.min_filter,
                     s.wrap_s, s.wrap_t, u, v, c1);
    for (int c = 0; c < 4; c++) out[c] = tex_lerp(frac, c0[c], c1[c]);
  }

  uint32_t bits[4];
  for (int c = 0; c < 4; c++) {
    memcpy(&bits[c], &out[c], 4);
    g_spr[dbank * 8 + c] = bits[c];
  }
  g_spr_busy &= ~(1u << dbank);
  if (sparse) {
    // Residency writeback (stex only): destination bank slot 4.
    // No residency bitmap exists in this descriptor model, so
    // the resource is fully resident by construction: the
    // resident constant (see the S3 block comment).
    g_spr[dbank * 8 + 4] = kResidentCode;
    fprintf(stdout,
            "XLgpu stex.%s img=%llu samp=%llu u=0x%08x v=0x%08x lod=0x%08x "
            "r=0x%08x g=0x%08x b=0x%08x a=0x%08x res=0x%08x\n",
            funct3 == 0 ? "sample" : "sample.lod",
            (unsigned long long)img_handle, (unsigned long long)samp_handle,
            u_bits, v_bits, lod_bits_in, bits[0], bits[1], bits[2], bits[3],
            kResidentCode);
  } else {
    fprintf(stdout,
            "XLgpu tex.%s img=%llu samp=%llu u=0x%08x v=0x%08x lod=0x%08x "
            "r=0x%08x g=0x%08x b=0x%08x a=0x%08x\n",
            funct3 == 0 ? "sample" : "sample.lod",
            (unsigned long long)img_handle, (unsigned long long)samp_handle,
            u_bits, v_bits, lod_bits_in, bits[0], bits[1], bits[2], bits[3]);
  }
  spr_sync_bank(p, dbank);  // Landing 3: dst bank may be mapped
  return pc + 4;
}

reg_t do_tex(processor_t* p, insn_t insn, reg_t pc) {
  return tex_sample_exec(p, insn, pc, false);
}

// stex group (pinned 2026-12-07): funct7 low-5 tag 0x05 on
// custom-1, beside tex and iatom -- the sparse tex/image forms,
// mirroring tex's funct3 space; every executed form additionally
// writes the per-lane residency code to destination bank slot 4.
// Un-reserved
// by the user's ruling of 2026-12-07: per-form scope mirrors
// tex exactly -- sample / sample.lod execute (through
// tex_sample_exec, with the residency writeback); sample.bias /
// gather / fetch / load and the reserved funct3 6/7 trap here,
// per-form, exactly as their tex counterparts trap in the scope
// check above.
reg_t do_stex(processor_t* p, insn_t insn, reg_t pc) {
  uint32_t funct3 = insn.funct3();
  if (funct3 != 0 && funct3 != 1) tex_illegal(insn);
  return tex_sample_exec(p, insn, pc, true);
}

// ---------------------------------------------------------------------------
// S5: SFU approximations (custom-0, funct7 0x20-0x26, funct3=0, rs2=0;
// rd/rs1 are x-register numbers). The algorithms are the D-ISA-12
// contract algorithms of /Local/chenpeng/lgpu/docs/SFU_Algorithms.md,
// ported op-for-op from the Mesa interpreter's verified C helper block
// (lp_lgpu_interp.c, fork commit 962faf2) and re-verified here against
// tools/sfu_ref.py by the directed differential (see sfu_harness.c /
// sfu_diff.py). Every step is one f32 operation (RNE, single-rounded
// fmaf); no double precision anywhere. Canonical NaN is 0x7FC00000.
//
// FTZ/DAZ: the Mesa side found the driver thread's MXCSR FTZ/DAZ bits
// silently flushing denormals inside these helpers (log2/sin returning
// the x==0 result for all denormal inputs). Spike's own process does
// not set FTZ/DAZ (default MXCSR 0x1F80), but the extlib shares the
// host process with whatever loads it, so do_sfu clears FTZ (0x8000)
// and DAZ (0x0040) for the duration of each SFU execution and restores
// the caller's MXCSR on exit -- the same discipline as the Mesa side.
// Denormal-sensitive steps are additionally bit-exact by construction:
// the scalings are by exact powers of two and the final exp2 denormal
// scaling rounds exactly once, as the doc specifies.
// FP contraction: contractible a*b+c patterns are split across
// separate statements below so no compiler fma contraction can change
// a rounding step (the extlib is built without -ffp-contract=off
// because the S3 tex paths rely on the existing flags).
// ---------------------------------------------------------------------------

#if defined(__x86_64__)
#include <xmmintrin.h>
struct sfu_mxcsr_guard_t {
  unsigned saved;
  sfu_mxcsr_guard_t() : saved(_mm_getcsr()) { _mm_setcsr(saved & ~0x8040u); }
  ~sfu_mxcsr_guard_t() { _mm_setcsr(saved); }
};
#else
struct sfu_mxcsr_guard_t {
  sfu_mxcsr_guard_t() {}
};
#endif

constexpr uint32_t SFU_CANON_NAN = 0x7FC00000u;
constexpr uint32_t SFU_INF_BITS = 0x7F800000u;

uint32_t sfu_bits(float f) {
  uint32_t b;
  memcpy(&b, &f, 4);
  return b;
}

float sfu_float(uint32_t b) {
  float f;
  memcpy(&f, &b, 4);
  return f;
}

// Bit pattern of 2^k for -149 <= k <= 127 (exact).
uint32_t sfu_pow2_bits(int k) {
  if (k >= -126) return (uint32_t)(k + 127) << 23;
  return 1u << (k + 149);
}

// Horner in fma form: p = c_n; p = fmaf(p, x, c_i) descending.
// Coefficients are given lowest-degree first as f32 bit patterns.
float sfu_horner(const uint32_t* coef, unsigned n, float x) {
  float p = sfu_float(coef[n - 1]);
  for (int i = (int)n - 2; i >= 0; i--) p = fmaf(p, x, sfu_float(coef[i]));
  return p;
}

const uint32_t sfu_exp2_coefs[7] = {0x3F800000u, 0x3F317219u, 0x3E75FDF0u,
                                    0x3D635716u, 0x3C1D94F2u, 0x3AAFC47Fu,
                                    0x3922363Fu};
const uint32_t sfu_log2_coefs[6] = {0x4038AA3Bu, 0x3F76384Fu, 0x3F13BB62u,
                                    0x3ED30CFDu, 0x3EA3CC70u, 0x3E90D7D3u};
const uint32_t sfu_sin_coefs[7] = {0x3F800000u, 0xBE2AAAABU, 0x3C088889u,
                                   0xB9500CFFu, 0x3638EE84u, 0xB2D702C7u,
                                   0x2F297305u};
const uint32_t sfu_cos_coefs[7] = {0x3F800000u, 0xBF000000u, 0x3D2AAAABU,
                                   0xBAB60B5Du, 0x37D00BE2u, 0xB493C636u,
                                   0x3108CDF7u};

bool sfu_is_nan(uint32_t bits) {
  return ((bits >> 23) & 0xFF) == 0xFF && (bits & 0x7FFFFF) != 0;
}

// 1/x for a finite positive f32 bit pattern (not zero).
uint32_t sfu_rcp_positive(uint32_t a) {
  uint32_t x = a;
  uint32_t out_scale = 0;
  if (a < 0x00800000u) {  // denormal input
    x = sfu_bits(sfu_float(x) * sfu_float(sfu_pow2_bits(64)));
    out_scale = sfu_pow2_bits(64);
  } else if (a >= 0x7E800000u) {  // x >= 2^126: result denormal-range
    x = sfu_bits(sfu_float(x) * sfu_float(sfu_pow2_bits(-64)));
    out_scale = sfu_pow2_bits(-64);
  }
  float y = sfu_float(0x7EF311C7u - x);  // seed bit trick
  const float nx = -sfu_float(x);
  for (int i = 0; i < 3; i++) y = y * fmaf(nx, y, 2.0f);
  if (out_scale) y = y * sfu_float(out_scale);
  return sfu_bits(y);
}

uint32_t sfu_rcp(uint32_t bits) {
  if (sfu_is_nan(bits)) return SFU_CANON_NAN;
  const uint32_t sign = bits & 0x80000000u;
  const uint32_t a = bits & 0x7FFFFFFFu;
  if (a == SFU_INF_BITS) return sign;               // rcp(+-inf) = +-0
  if (a == 0) return sign | SFU_INF_BITS;           // rcp(+-0) = +-inf
  return sign | sfu_rcp_positive(a);
}

// 1/sqrt(x) for a finite positive f32 bit pattern (not zero).
uint32_t sfu_rsqrt_positive(uint32_t a) {
  uint32_t x = a;
  uint32_t out_scale = 0;
  if (a < 0x00800000u) {  // denormal input
    x = sfu_bits(sfu_float(x) * sfu_float(sfu_pow2_bits(64)));
    out_scale = sfu_pow2_bits(32);
  } else if (a >= 0x7E800000u) {  // x >= 2^126: seed degrades at the top
    x = sfu_bits(sfu_float(x) * sfu_float(sfu_pow2_bits(-64)));
    out_scale = sfu_pow2_bits(-32);
  }
  float y = sfu_float(0x5F3759DFu - (x >> 1));  // seed bit trick
  const float h = 0.5f * sfu_float(x);          // exact
  const float nh = -h;
  for (int i = 0; i < 4; i++) {
    const float t = y * y;
    y = y * fmaf(nh, t, 1.5f);
  }
  if (out_scale) y = y * sfu_float(out_scale);
  return sfu_bits(y);
}

uint32_t sfu_rsqrt(uint32_t bits) {
  if (sfu_is_nan(bits)) return SFU_CANON_NAN;
  const uint32_t sign = bits & 0x80000000u;
  const uint32_t a = bits & 0x7FFFFFFFu;
  if (a == 0) return sign | SFU_INF_BITS;  // rsqrt(+-0) = +-inf
  if (sign) return SFU_CANON_NAN;          // x < 0 (incl. -inf)
  if (a == SFU_INF_BITS) return 0;         // rsqrt(+inf) = +0
  return sfu_rsqrt_positive(a);
}

uint32_t sfu_sqrt_approx(uint32_t bits) {
  if (sfu_is_nan(bits)) return SFU_CANON_NAN;
  const uint32_t sign = bits & 0x80000000u;
  const uint32_t a = bits & 0x7FFFFFFFu;
  if (a == 0) return bits;                 // sqrt(+-0) = +-0
  if (sign) return SFU_CANON_NAN;          // x < 0 (incl. -inf)
  if (a == SFU_INF_BITS) return SFU_INF_BITS;  // sqrt(+inf) = +inf
  const float fx = sfu_float(bits);
  const float r = sfu_float(sfu_rsqrt_positive(a));
  float s = fx * r;
  const float e = fmaf(-s, s, fx);         // residual
  const float he = 0.5f * e;               // exact
  s = fmaf(he, r, s);
  return sfu_bits(s);
}

uint32_t sfu_exp2(uint32_t bits) {
  if (sfu_is_nan(bits)) return SFU_CANON_NAN;
  if (bits == SFU_INF_BITS) return SFU_INF_BITS;  // exp2(+inf) = +inf
  if (bits == (0x80000000u | SFU_INF_BITS)) return 0;  // exp2(-inf) = +0
  const float fx = sfu_float(bits);
  if (fx >= 128.0f) return SFU_INF_BITS;
  if (fx <= -150.0f) return 0;
  int n = (int)nearbyintf(fx);  // RNE, exact here
  const float f = fx - (float)n;  // exact
  float p = sfu_horner(sfu_exp2_coefs, 7, f);
  if (n == 128) {
    p = p * 2.0f;
    n = 127;
  }
  if (n >= -125) return sfu_bits(p * sfu_float(sfu_pow2_bits(n)));
  // Denormal-result range: two exact scalings, one final rounding.
  float q = p * sfu_float(sfu_pow2_bits(n + 64));
  return sfu_bits(q * sfu_float(sfu_pow2_bits(-64)));
}

uint32_t sfu_log2(uint32_t bits) {
  if (sfu_is_nan(bits)) return SFU_CANON_NAN;
  const uint32_t sign = bits & 0x80000000u;
  const uint32_t a = bits & 0x7FFFFFFFu;
  if (a == 0) return 0x80000000u | SFU_INF_BITS;  // log2(+-0) = -inf
  if (sign) return SFU_CANON_NAN;                 // x < 0 (incl. -inf)
  if (a == SFU_INF_BITS) return SFU_INF_BITS;     // log2(+inf) = +inf
  int e_adj = 0;
  uint32_t xb = bits;
  if (a < 0x00800000u) {  // denormal input
    xb = sfu_bits(sfu_float(xb) * sfu_float(sfu_pow2_bits(32)));
    e_adj = -32;
  }
  const uint32_t sig = xb & 0x7FFFFFu;
  const int biased = (int)((xb >> 23) & 0xFF);
  uint32_t m;
  int e;
  if (sig >= 0x3504F4u) {  // 1+f >= sqrt(2)
    m = (126u << 23) | sig;  // m = (1+f)/2 in [sqrt(2)/2, 1)
    e = biased - 127 + 1 + e_adj;
  } else {
    m = (127u << 23) | sig;  // m = 1+f in [1, sqrt(2))
    e = biased - 127 + e_adj;
  }
  const float mf = sfu_float(m);
  const float num = mf - 1.0f;        // exact (Sterbenz)
  const float hi = mf + 1.0f;         // rounded
  const float lo = mf - (hi - 1.0f);  // exact residual: hi + lo == m + 1
  const float s0 = num / hi;
  // One residual-corrected division step (split across statements so
  // no fma contraction can merge the lo*s0 product into the fma).
  float r = fmaf(-hi, s0, num);
  const float los0 = lo * s0;
  r = r - los0;
  const float s = s0 + r / hi;
  const float t = s * s;
  const float q = sfu_horner(sfu_log2_coefs, 6, t);
  return sfu_bits(fmaf(s, q, (float)e));
}

// Fold |x| in (pi/2, pi] to pi - |x| (exact, Sterbenz); *swapped set.
// For |x| > pi (outside the specified domain) this still mirrors
// sfu_ref.py exactly: y = PI - a goes negative and the same f32 steps
// follow, so the differential can compare those inputs too.
float sfu_trig_fold(uint32_t a, bool* swapped) {
  if (a > 0x3FC90FDBU) {  // |x| > f32(pi/2)
    *swapped = true;
    return sfu_float(0x40490FDBU) - sfu_float(a);
  }
  *swapped = false;
  return sfu_float(a);
}

uint32_t sfu_sin(uint32_t bits) {
  const uint32_t a = bits & 0x7FFFFFFFu;
  if (a >= SFU_INF_BITS) return SFU_CANON_NAN;  // NaN or +-inf
  bool swapped;
  const float y = sfu_trig_fold(a, &swapped);
  const float t = y * y;
  const float r = y * sfu_horner(sfu_sin_coefs, 7, t);
  return (bits & 0x80000000u) | sfu_bits(r);
}

uint32_t sfu_cos(uint32_t bits) {
  const uint32_t a = bits & 0x7FFFFFFFu;
  if (a >= SFU_INF_BITS) return SFU_CANON_NAN;  // NaN or +-inf
  bool swapped;
  const float y = sfu_trig_fold(a, &swapped);
  const float t = y * y;
  float r = sfu_horner(sfu_cos_coefs, 7, t);
  if (swapped) r = -r;  // cos(pi - a) = -cos(a)
  return sfu_bits(r);
}

reg_t do_sfu(processor_t* p, insn_t insn, reg_t pc) {
  uint32_t funct7 = (insn.bits() >> 25) & 0x7F;
  if (funct7 < 0x20 || funct7 > 0x26 || insn.funct3() != 0 ||
      insn.rs2() != 0)
    tex_illegal(insn);
  sfu_mxcsr_guard_t guard;  // FTZ/DAZ cleared for the helpers (above)
  uint32_t in = (uint32_t)p->get_state()->XPR[insn.rs1()];
  uint32_t out;
  const char* name;
  switch (funct7) {
    case 0x20: out = sfu_rcp(in); name = "rcp"; break;
    case 0x21: out = sfu_rsqrt(in); name = "rsqrt"; break;
    case 0x22: out = sfu_sqrt_approx(in); name = "sqrt.approx"; break;
    case 0x23: out = sfu_sin(in); name = "sin"; break;
    case 0x24: out = sfu_cos(in); name = "cos"; break;
    case 0x25: out = sfu_exp2(in); name = "exp2"; break;
    default:   out = sfu_log2(in); name = "log2"; break;
  }
  p->get_state()->XPR.write(insn.rd(), (reg_t)(int32_t)out);
  fprintf(stdout, "XLgpu sfu.%s in=0x%08x out=0x%08x\n", name, in, out);
  return pc + 4;
}

}  // namespace

class xlgpu_t : public extension_t {
 public:
  // Registry name is "lgpu": Spike strips the x prefix of _xlgpu in
  // the ISA string before find_extension() (riscv/extensions.cc).
  const char* name() const override { return "lgpu"; }

  std::vector<insn_desc_t> get_instructions(const processor_t&) override {
    // insn_desc_t: {match, mask, fast, ...} — same handler in all slots,
    // following customext/cflush.cc.
    std::vector<insn_desc_t> insns = {
      // setrecon: funct7=0x00 + opcode custom-0; bits [24:12] are the
      // offset (funct3 position is offset bits), rd must be 0.
      {0x0000000B, 0xFE00007F, do_setrecon, do_setrecon, do_setrecon, do_setrecon, do_setrecon, do_setrecon, do_setrecon, do_setrecon},
      // setrecon.far: funct7=0x04; the 18-bit offset spans bits
      // [24:12] and [11:7], all inside the mask's don't-care field,
      // so the same match/mask shape and the same no-op handler
      // serve (single thread: the target is never used).
      {0x0800000B, 0xFE00007F, do_setrecon, do_setrecon, do_setrecon, do_setrecon, do_setrecon, do_setrecon, do_setrecon, do_setrecon},
      // kill / endpgm: funct7=0x03, funct3 0/1, opcode custom-0.
      {0x0600000B, 0xFE00707F, do_kill, do_kill, do_kill, do_kill, do_kill, do_kill, do_kill, do_kill},
      {0x0600100B, 0xFE00707F, do_endpgm, do_endpgm, do_endpgm, do_endpgm, do_endpgm, do_endpgm, do_endpgm, do_endpgm},
      // rtwrite / zwrite / fbfetch / stwrite / smaskwrite:
      // funct7=0x02, funct3 0/1/2/3/4, opcode custom-1.
      {0x0400002B, 0xFE00707F, do_rtwrite, do_rtwrite, do_rtwrite, do_rtwrite, do_rtwrite, do_rtwrite, do_rtwrite, do_rtwrite},
      {0x0400102B, 0xFE00707F, do_zwrite, do_zwrite, do_zwrite, do_zwrite, do_zwrite, do_zwrite, do_zwrite, do_zwrite},
      {0x0400202B, 0xFE00707F, do_fbfetch, do_fbfetch, do_fbfetch, do_fbfetch, do_fbfetch, do_fbfetch, do_fbfetch, do_fbfetch},
      {0x0400302B, 0xFE00707F, do_stwrite, do_stwrite, do_stwrite, do_stwrite, do_stwrite, do_stwrite, do_stwrite, do_stwrite},
      {0x0400402B, 0xFE00707F, do_smaskwrite, do_smaskwrite, do_smaskwrite, do_smaskwrite, do_smaskwrite, do_smaskwrite, do_smaskwrite, do_smaskwrite},
      // interp (M1): funct7=0x01, opcode custom-1; attr/mode are in
      // the mask's don't-care field and validated in do_interp.
      {0x0200002B, 0xFE00007F, do_interp, do_interp, do_interp, do_interp, do_interp, do_interp, do_interp, do_interp},
      // tex group (S3): (funct7 & 0x1F) == 0x03 on custom-1; aux bits
      // [31:30] are masked out and validated in do_tex, as is funct3.
      {0x0600002B, 0x3E00007F, do_tex, do_tex, do_tex, do_tex, do_tex, do_tex, do_tex, do_tex},
      // iatom group (2026-12-07): (funct7 & 0x1F) == 0x04 on
      // custom-1; reserved in this model — do_iatom traps, as the
      // unimplemented tex funct3s do.
      {0x0800002B, 0x3E00007F, do_iatom, do_iatom, do_iatom, do_iatom, do_iatom, do_iatom, do_iatom, do_iatom},
      // stex group (2026-12-07): (funct7 & 0x1F) == 0x05 on
      // custom-1; un-reserved the same day -- do_stex executes
      // sample / sample.lod (mirroring do_tex's scope) and
      // traps the remaining forms per-form, as their tex
      // counterparts do.
      {0x0A00002B, 0x3E00007F, do_stex, do_stex, do_stex, do_stex, do_stex, do_stex, do_stex, do_stex},
      // spr window switch group (Landing 3): (funct7 & 0x1F)
      // == 0x06 on custom-1 -- do_sprmap remaps the GPR window
      // (the retired transfer group's tag, reused).
      {0x0C00002B, 0x3E00007F, do_sprmap, do_sprmap, do_sprmap, do_sprmap, do_sprmap, do_sprmap, do_sprmap, do_sprmap},
      // spr push/pop group (2026-12-08): (funct7 & 0x1F) == 0x07
      // on custom-1; executed since Landing 2 -- do_sprpp moves
      // 1-2 banks through the stack (x2).
      {0x0E00002B, 0x3E00007F, do_sprpp, do_sprpp, do_sprpp, do_sprpp, do_sprpp, do_sprpp, do_sprpp, do_sprpp},
      // descriptor-query group (Landing 2): funct7 == 0x08 on
      // custom-1 (aux is part of the tag value: it must be 0);
      // funct3 selects size / levels / samples, validated in
      // do_dquery.
      {0x1000002B, 0x3E00007F, do_dquery, do_dquery, do_dquery, do_dquery, do_dquery, do_dquery, do_dquery, do_dquery},
      // SFU group (S5): custom-0 funct7 0x20-0x26, funct3=0, rs2=0
      // (mask covers funct7, rs2, funct3, opcode); do_sfu re-checks.
      {0x4000000B, 0xFFF0707F, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu},
      {0x4200000B, 0xFFF0707F, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu},
      {0x4400000B, 0xFFF0707F, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu},
      {0x4600000B, 0xFFF0707F, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu},
      {0x4800000B, 0xFFF0707F, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu},
      {0x4A00000B, 0xFFF0707F, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu},
      {0x4C00000B, 0xFFF0707F, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu, do_sfu},
    };
    return insns;
  }

  std::vector<disasm_insn_t*> get_disasms(const processor_t*) override {
    return {
      new disasm_insn_t("setrecon", 0x0000000B, 0xFE00007F, {}),
      new disasm_insn_t("setrecon.far", 0x0800000B, 0xFE00007F, {}),
      new disasm_insn_t("kill", 0x0600000B, 0xFE00707F, {}),
      new disasm_insn_t("endpgm", 0x0600100B, 0xFE00707F, {}),
      new disasm_insn_t("rtwrite", 0x0400002B, 0xFE00707F, {}),
      new disasm_insn_t("zwrite", 0x0400102B, 0xFE00707F, {}),
      new disasm_insn_t("fbfetch", 0x0400202B, 0xFE00707F, {}),
      new disasm_insn_t("interp", 0x0200002B, 0xFE00007F, {}),
      new disasm_insn_t("tex.sample", 0x0600002B, 0x3E00707F, {}),
      new disasm_insn_t("iatom.add", 0x0800002B, 0x3E00707F, {}),
      new disasm_insn_t("iatom.sub", 0x0800102B, 0x3E00707F, {}),
      new disasm_insn_t("iatom.min", 0x0800202B, 0x3E00707F, {}),
      new disasm_insn_t("iatom.max", 0x0800302B, 0x3E00707F, {}),
      new disasm_insn_t("iatom.and", 0x0800402B, 0x3E00707F, {}),
      new disasm_insn_t("iatom.or", 0x0800502B, 0x3E00707F, {}),
      new disasm_insn_t("iatom.xor", 0x0800602B, 0x3E00707F, {}),
      new disasm_insn_t("iatom.xchg", 0x0800702B, 0x3E00707F, {}),
      new disasm_insn_t("stex.sample", 0x0A00002B, 0x3E00707F, {}),
      new disasm_insn_t("stex.sample.lod", 0x0A00102B, 0x3E00707F, {}),
      new disasm_insn_t("stex.sample.bias", 0x0A00202B, 0x3E00707F, {}),
      new disasm_insn_t("stex.gather", 0x0A00302B, 0x3E00707F, {}),
      new disasm_insn_t("stex.fetch", 0x0A00402B, 0x3E00707F, {}),
      new disasm_insn_t("stex.load", 0x0A00502B, 0x3E00707F, {}),
      // spr groups: the switch forms are told apart by the
      // wait bit (aux bit0), so their masks cover the whole
      // funct7; the divergent marker (aux bit1) does not change
      // the name. push/pop follow the iatom family pattern
      // (funct3 names the op, aux = bank count is don't-care).
      new disasm_insn_t("spr.map", 0x0C00002B, 0xFE00007F, {}),
      new disasm_insn_t("spr.map.sync", 0x4C00002B, 0xFE00007F, {}),
      new disasm_insn_t("spr.map", 0x8C00002B, 0xFE00007F, {}),
      new disasm_insn_t("spr.map.sync", 0xCC00002B, 0xFE00007F, {}),
      new disasm_insn_t("spr.push", 0x0E00002B, 0x3E00707F, {}),
      new disasm_insn_t("spr.pop", 0x0E00102B, 0x3E00707F, {}),
      new disasm_insn_t("dquery.size", 0x1000002B, 0x3E00707F, {}),
      new disasm_insn_t("dquery.levels", 0x1000102B, 0x3E00707F, {}),
      new disasm_insn_t("dquery.samples", 0x1000202B, 0x3E00707F, {}),
      new disasm_insn_t("dquery.lodq", 0x1000302B, 0x3E00707F, {}),
      new disasm_insn_t("sfu.rcp", 0x4000000B, 0xFFF0707F, {}),
      new disasm_insn_t("sfu.rsqrt", 0x4200000B, 0xFFF0707F, {}),
      new disasm_insn_t("sfu.sqrt.approx", 0x4400000B, 0xFFF0707F, {}),
      new disasm_insn_t("sfu.sin", 0x4600000B, 0xFFF0707F, {}),
      new disasm_insn_t("sfu.cos", 0x4800000B, 0xFFF0707F, {}),
      new disasm_insn_t("sfu.exp2", 0x4A00000B, 0xFFF0707F, {}),
      new disasm_insn_t("sfu.log2", 0x4C00000B, 0xFFF0707F, {}),
    };
  }

  std::vector<csr_t_p> get_csrs(processor_t& proc) const override {
    // Lane-0 values by default: identity CSRs read 0 unless the
    // harness programmed the launch identity; warpwidth = 32.
    std::vector<csr_t_p> csrs;
    auto add = [&](reg_t addr, reg_t val) {
      csrs.push_back(std::make_shared<xlgpu_const_csr_t>(&proc, addr, val));
    };
    add(0x8C0, 0);  // lgpu.laneid
    // tid / wgid: harness-programmed launch identity (S4, see the
    // g_tid_* / g_wgid_* slots above); reads return the programmed
    // invocation's coordinates, writes are the launcher's prerogative.
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8C1, &g_tid_x));
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8C2, &g_tid_y));
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8C3, &g_tid_z));
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8C4, &g_wgid_x));
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8C5, &g_wgid_y));
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8C6, &g_wgid_z));
    add(0x8C7, 32); // lgpu.wgsize.x (one warp)
    add(0x8C8, 1);  // lgpu.wgsize.y
    add(0x8C9, 1);  // lgpu.wgsize.z
    add(0x8CA, 1);  // lgpu.gridsize.x
    add(0x8CB, 1);  // lgpu.gridsize.y
    add(0x8CC, 1);  // lgpu.gridsize.z
    add(0x8CD, 0);  // lgpu.warpid
    add(0x8CE, 0);  // lgpu.coreid
    add(0x8CF, 0);  // lgpu.sliceid
    add(0x8D0, 0);  // lgpu.pix.x (lane 0 at stamp origin)
    add(0x8D1, 0);  // lgpu.pix.y
    add(0x8D2, 0);  // lgpu.primid
    add(0x8D3, 0);  // lgpu.sampleid
    add(0x8D4, 1);  // lgpu.facing (front)
    add(0x8D5, 0);  // lgpu.helper
    add(0x8D6, 0);  // lgpu.vertexid
    add(0x8D7, 0);  // lgpu.instanceid
    add(0x8D8, 0);  // lgpu.baseinstance
    add(0x8D9, 0);  // lgpu.viewindex
    add(0x8E0, 32); // lgpu.warpwidth
    add(0x8E1, 2);  // lgpu.stage (CS: harness is stage-neutral)
    add(0x8E2, 0);  // lgpu.slmsize
    // lgpu.samplemaskin (xlate-smalls): FS launch state the
    // harness may publish, like the tid/wgid slots above.
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8DB, &g_samplemaskin));
    // lgpu.clock.lo/hi (xlate-smalls): live host monotonic ns.
    csrs.push_back(std::make_shared<xlgpu_clock_csr_t>(&proc, 0x8DC, false));
    csrs.push_back(std::make_shared<xlgpu_clock_csr_t>(&proc, 0x8DD, true));
    // lgpu.drawid (Landing 2): VS launch state the harness may
    // publish, like samplemaskin above; 0 for a single draw.
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8DE, &g_drawid));
    // lgpu.sprmap (Landing 3): live mapping state, not a constant.
    csrs.push_back(std::make_shared<xlgpu_sprmap_csr_t>(&proc, 0x8DA));
    // Harness-only capture pointer (not an ISA CSR).
    csrs.push_back(std::make_shared<xlgpu_capture_csr_t>(&proc, 0x8F0));
    // Harness-only descriptor-table launch state (S3, not ISA CSRs).
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8F1, &g_imgtab_base));
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8F2, &g_imgtab_bytes));
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8F3, &g_samptab_base));
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8F4, &g_samptab_bytes));
    // Harness-only interp launch state (M1, not an ISA CSR).
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8F5, &g_interp_base));
    return csrs;
  }

  void reset(processor_t&) override { g_dead = false; g_spr_base = 0; }
};

REGISTER_EXTENSION(lgpu, []() { static xlgpu_t ext; return &ext; })
