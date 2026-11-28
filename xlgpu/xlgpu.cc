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
//   CSRs: laneid 0x8C0, tid.x/y/z 0x8C1-0x8C3, wgid 0x8C4-0x8C6,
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
#include <cstdio>
#include <cstring>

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
    };
  }

  std::vector<csr_t_p> get_csrs(processor_t& proc) const override {
    // Lane-0 values: every per-lane identity reads 0; warpwidth = 32.
    std::vector<csr_t_p> csrs;
    auto add = [&](reg_t addr, reg_t val) {
      csrs.push_back(std::make_shared<xlgpu_const_csr_t>(&proc, addr, val));
    };
    add(0x8C0, 0);  // lgpu.laneid
    add(0x8C1, 0);  // lgpu.tid.x
    add(0x8C2, 0);  // lgpu.tid.y
    add(0x8C3, 0);  // lgpu.tid.z
    add(0x8C4, 0);  // lgpu.wgid.x
    add(0x8C5, 0);  // lgpu.wgid.y
    add(0x8C6, 0);  // lgpu.wgid.z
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
    return csrs;
  }

  void reset(processor_t&) override { g_dead = false; }
};

REGISTER_EXTENSION(lgpu, []() { static xlgpu_t ext; return &ext; })
