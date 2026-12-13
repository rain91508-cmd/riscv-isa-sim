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
// The kernel's register footprint is caller-saved registers plus
// sp (the translator's kernels preserve the callee-saved set):
// s0/ra are preserved here, and no s-register is touched by the
// kernel.
    .text
    .globl lgpu_cs_invoke
lgpu_cs_invoke:
    addi sp, sp, -8
    sw   s0, 0(sp)
    sw   ra, 4(sp)
    mv   s0, sp
    mv   sp, a3
    jalr ra, a2
    mv   sp, s0
    lw   s0, 0(sp)
    lw   ra, 4(sp)
    addi sp, sp, 8
    ret
