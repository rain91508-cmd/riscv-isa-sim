// start.S — bare-metal entry for the Xlgpu Spike harness / directed tests.
// Spike boots at 0x80000000 in M-mode; set up a stack and call main.
// main's return value becomes the HTIF exit code via tohost.
    .section .text.start
    .globl _start
_start:
    // Fail fast on any trap: exit via tohost with code 0xEE (238).
    la      t0, _trap_handler
    csrw    mtvec, t0
    // Enable FP state (mstatus.FS = Dirty) — Spike resets with
    // FS=Off, so FP instructions trap until this is set. Under
    // the Zfinx-family base the FP ops execute on the x file,
    // but the FS field still gates them.
    li      t0, 0x6000
    csrs    mstatus, t0
    la      sp, _stack_top
    la      t0, _bss_start
    la      t1, _bss_end
1:  bgeu    t0, t1, 2f
    sw      zero, 0(t0)
    addi    t0, t0, 4
    j       1b
2:  call    main
    // a0 = exit code; tohost = (code << 1) | 1 (the .dword field's
    // high half stays zero from its static initializer)
    slli    a0, a0, 1
    ori     a0, a0, 1
    la      t0, tohost
    sw      a0, 0(t0)
1:  j       1b

    .section .text.start
    // The handler must be 4-byte aligned: mtvec's low two bits are the
    // trap mode, so a handler at 4k+2 silently vectors traps elsewhere
    // (bitten by the S3 tex_illegal tests, whose layout put it at +2).
    .balign 4
_trap_handler:
    li      t0, (0xEE << 1) | 1
    la      t1, tohost
    sw      t0, 0(t1)
1:  j       1b

    .section .tohost, "aw", @progbits
    .align 6
    .globl tohost
tohost:   .dword 0
    .align 6
    .globl fromhost
fromhost: .dword 0
