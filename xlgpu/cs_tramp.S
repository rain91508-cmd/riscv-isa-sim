// cs_tramp.S -- S4 CS launch trampoline.
//
// The SAXPY kernel is a raw word stream, not an ABI function: it
// assumes sp is its own per-lane stack top on entry, adjusts sp by
// -256 itself, and leaves through endpgm, which the extlib implements
// as a return to ra -- so the kernel's own epilogue (addi sp / ret)
// never executes and sp must be restored by the caller.
//
//   a0 = param block pointer   (CS launch ABI, ISA spec section 9)
//   a1 = workgroup linear ID
//   a2 = kernel entry (word-stream address)
//   a3 = per-lane stack top
// The kernel's register footprint (verified against the disassembly
// of the 46 words) is sp, t6, a0-a4, fa3-fa5: s0/ra are preserved
// here, and no s-register is touched by the kernel.
    .text
    .globl lgpu_cs_invoke
lgpu_cs_invoke:
    addi sp, sp, -16
    sd   s0, 0(sp)
    sd   ra, 8(sp)
    mv   s0, sp
    mv   sp, a3
    jalr ra, a2
    mv   sp, s0
    ld   s0, 0(sp)
    ld   ra, 8(sp)
    addi sp, sp, 16
    ret
