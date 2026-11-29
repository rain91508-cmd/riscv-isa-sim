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
//   kill:     custom-0, funct7=0x03, funct3=0  -> 0x0600000B
//   endpgm:   custom-0, funct7=0x03, funct3=1  -> 0x0600100B
//   rtwrite:  custom-1, funct7=0x02, funct3=0; rs1 = x-reg holding the
//             RT index, rd-field = first of 4 consecutive f-regs (r,g,b,a)
//   zwrite:   custom-1, funct7=0x02, funct3=1; rd-field = depth f-reg
//   tex.sample / tex.sample.lod (S3): custom-1 tex group below.
//   CSRs: laneid 0x8C0, tid.x/y/z 0x8C1-0x8C3, wgid 0x8C4-0x8C6
//         (S4: tid/wgid are backed by RW launch-state slots so the
//         harness, acting as the CS launcher, can program the
//         invocation identity before each kernel call; all other
//         identity CSRs stay constant lane-0 values),
//         wgsize 0x8C7-0x8C9, gridsize 0x8CA-0x8CC, warpid 0x8CD,
//         coreid 0x8CE, sliceid 0x8CF, pix.x 0x8D0, pix.y 0x8D1,
//         primid 0x8D2, sampleid 0x8D3, facing 0x8D4, helper 0x8D5,
//         vertexid 0x8D6, instanceid 0x8D7, warpwidth 0x8E0,
//         stage 0x8E1, slmsize 0x8E2.
//
// Semantics (documented gaps vs the warp ISA in README.md):
//   setrecon: no-op (no divergence in a single thread).
//   kill:     sets a dead flag; later rtwrite/zwrite side effects are
//             suppressed. Data flow continues (deferred-kill shape).
//   endpgm:   returns control to the address in ra (the harness exit
//             path) instead of halting the hart, so the harness can
//             inspect the capture and exit via tohost with a verdict.
//   rtwrite/zwrite capture: if the harness programmed the capture
//             address through the harness-only writable CSR
//             lgpu.capture (0x8F0, NOT part of the ISA CSR map), the
//             record is stored to guest memory there:
//               +0  u32 rtwrite_count   +4  u32 rt index
//               +8  u32 r bits          +12 u32 g bits
//               +16 u32 b bits          +20 u32 a bits
//               +24 u32 zwrite_count    +28 u32 depth bits
//               +32 u32 dead (kill seen)+36 u32 endpgm_count
//             A structured line is also printed to stdout either way.

#include "insn_macros.h"
#include "extension.h"
#include "decode_macros.h"
#include "csrs.h"
#include "mmu.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include "trap.h"

namespace {

// Harness-shared capture state (single hart in this milestone).
reg_t g_capture_addr = 0;
bool g_dead = false;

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
    bits[i] = f32(p->get_state()->FPR[fb + i]).v;
  fprintf(stdout, "XLgpu rtwrite rt=%u r=0x%08x g=0x%08x b=0x%08x a=0x%08x%s\n",
          rt, bits[0], bits[1], bits[2], bits[3], g_dead ? " (dead, suppressed)" : "");
  if (!g_dead) {
    capture_store(p, 0, capture_load(p, 0) + 1);
    capture_store(p, 4, rt);
    for (int i = 0; i < 4; i++) capture_store(p, 8 + 4 * i, bits[i]);
  }
  return pc + 4;
}

reg_t do_zwrite(processor_t* p, insn_t insn, reg_t pc) {
  uint32_t bits = f32(p->get_state()->FPR[insn.rd()]).v;
  fprintf(stdout, "XLgpu zwrite depth=0x%08x%s\n", bits, g_dead ? " (dead, suppressed)" : "");
  if (!g_dead) {
    capture_store(p, 24, capture_load(p, 24) + 1);
    capture_store(p, 28, bits);
  }
  return pc + 4;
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
// tex.sample.lod: lod = f[base+4] + lod_bias (f32), clamped to
// [min_lod_x16/16, max_lod_x16/16]. Level/filter selection:
//   lod <= 0 -> level 0 with mag_filter.
//   mip NONE -> level 0 (min_filter when lod > 0).
//   mip NEAREST -> level = clamp(floor(lod + 0.5), 0, levels-1),
//                  min_filter.
//   mip LINEAR -> lod clamped to levels-1; levels floor/ceil sampled
//                  with min_filter and blended lerp(frac, c0, c1).
// ---------------------------------------------------------------------------

// S4 CS launch identity: the values the tid.x/y/z (0x8C1-0x8C3) and
// wgid.x/y/z (0x8C4-0x8C6) CSRs return. The harness writes them before
// each kernel invocation (gid = wgid.x * wgsize.x + tid.x in the
// kernel's own arithmetic); they reset to lane-0 / workgroup-0.
reg_t g_tid_x = 0, g_tid_y = 0, g_tid_z = 0;
reg_t g_wgid_x = 0, g_wgid_y = 0, g_wgid_z = 0;

reg_t g_imgtab_base = 0, g_imgtab_bytes = 0;
reg_t g_samptab_base = 0, g_samptab_bytes = 0;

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

reg_t do_tex(processor_t* p, insn_t insn, reg_t pc) {
  uint32_t funct3 = insn.funct3();
  uint32_t funct7 = (insn.bits() >> 25) & 0x7F;
  if ((funct7 & 0x1F) != 0x03 || (funct7 >> 5) != 0) tex_illegal(insn);
  if (funct3 != 0 && funct3 != 1) tex_illegal(insn);  // S3 scope only
  unsigned base = insn.rd();
  if (base + 4 > 31) tex_illegal(insn);
  if (g_imgtab_bytes == 0 || g_samptab_bytes == 0) tex_illegal(insn);

  reg_t img_handle = p->get_state()->XPR[insn.rs1()];
  reg_t samp_handle = p->get_state()->XPR[insn.rs2()];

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

  // Read the in-place f-register group BEFORE writing results.
  uint32_t u_bits = f32(p->get_state()->FPR[base + 0]).v;
  uint32_t v_bits = f32(p->get_state()->FPR[base + 1]).v;
  uint32_t lod_bits_in = f32(p->get_state()->FPR[base + 4]).v;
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
    p->get_state()->FPR.write(base + c, freg(f32(bits[c])));
  }
  fprintf(stdout,
          "XLgpu tex.%s img=%llu samp=%llu u=0x%08x v=0x%08x lod=0x%08x "
          "r=0x%08x g=0x%08x b=0x%08x a=0x%08x\n",
          funct3 == 0 ? "sample" : "sample.lod",
          (unsigned long long)img_handle, (unsigned long long)samp_handle,
          u_bits, v_bits, lod_bits_in, bits[0], bits[1], bits[2], bits[3]);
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
      // kill / endpgm: funct7=0x03, funct3 0/1, opcode custom-0.
      {0x0600000B, 0xFE00707F, do_kill, do_kill, do_kill, do_kill, do_kill, do_kill, do_kill, do_kill},
      {0x0600100B, 0xFE00707F, do_endpgm, do_endpgm, do_endpgm, do_endpgm, do_endpgm, do_endpgm, do_endpgm, do_endpgm},
      // rtwrite / zwrite: funct7=0x02, funct3 0/1, opcode custom-1.
      {0x0400002B, 0xFE00707F, do_rtwrite, do_rtwrite, do_rtwrite, do_rtwrite, do_rtwrite, do_rtwrite, do_rtwrite, do_rtwrite},
      {0x0400102B, 0xFE00707F, do_zwrite, do_zwrite, do_zwrite, do_zwrite, do_zwrite, do_zwrite, do_zwrite, do_zwrite},
      // tex group (S3): (funct7 & 0x1F) == 0x03 on custom-1; aux bits
      // [31:30] are masked out and validated in do_tex, as is funct3.
      {0x0600002B, 0x3E00007F, do_tex, do_tex, do_tex, do_tex, do_tex, do_tex, do_tex, do_tex},
    };
    return insns;
  }

  std::vector<disasm_insn_t*> get_disasms(const processor_t*) override {
    return {
      new disasm_insn_t("setrecon", 0x0000000B, 0xFE00007F, {}),
      new disasm_insn_t("kill", 0x0600000B, 0xFE00707F, {}),
      new disasm_insn_t("endpgm", 0x0600100B, 0xFE00707F, {}),
      new disasm_insn_t("rtwrite", 0x0400002B, 0xFE00707F, {}),
      new disasm_insn_t("zwrite", 0x0400102B, 0xFE00707F, {}),
      new disasm_insn_t("tex.sample", 0x0600002B, 0x3E00707F, {}),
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
    add(0x8E0, 32); // lgpu.warpwidth
    add(0x8E1, 2);  // lgpu.stage (CS: harness is stage-neutral)
    add(0x8E2, 0);  // lgpu.slmsize
    // Harness-only capture pointer (not an ISA CSR).
    csrs.push_back(std::make_shared<xlgpu_capture_csr_t>(&proc, 0x8F0));
    // Harness-only descriptor-table launch state (S3, not ISA CSRs).
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8F1, &g_imgtab_base));
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8F2, &g_imgtab_bytes));
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8F3, &g_samptab_base));
    csrs.push_back(std::make_shared<xlgpu_rw_csr_t>(&proc, 0x8F4, &g_samptab_bytes));
    return csrs;
  }

  void reset(processor_t&) override { g_dead = false; }
};

REGISTER_EXTENSION(lgpu, []() { static xlgpu_t ext; return &ext; })
