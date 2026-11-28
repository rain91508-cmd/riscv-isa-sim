# Xlgpu Spike extlib + shader-runner harness (LGPU S2, Part 2)

Single-thread (lane-0) Xlgpu support for Spike: Spike is the base-ISA
oracle and never models a warp. No Spike core sources are modified —
everything here is new files in this directory, built as a dynamically
loaded extlib.

## Build

Prerequisite: Spike itself, built in `../build`:

```
cd /Local/chenpeng/riscv-isa-sim && git submodule update --init berkeley-softfloat-3
mkdir -p build && cd build && ../configure && make -j$(nproc)
```

(Configure line used in S2: plain `../configure`, no extra flags.
`dtc` and boost were already installed on whss5; the only missing piece
was the un-initialized berkeley-softfloat-3 submodule.)

Then:

```
cd /Local/chenpeng/riscv-isa-sim/xlgpu && make && make directed
```

`make` builds `liblgpu.so` (the extlib), generates `fs_words.h` /
`vs_words.h` from the S1 shader sources with the LGPU repo's
`tools/lgpu_asm.py`, and builds `harness.elf` with the prebuilt clang
from `/Local/chenpeng/lavapipe-demo/deps/llvm/bin`
(`--target=riscv64 -march=rv64imafd_zicsr_zba_zbb_zbs_zca_zfh`).

## Run

```
./run_differential.sh            # harness + all directed groups
```

Harness only:

```
../build/spike --extlib=./liblgpu.so \
    --isa=rv64imafd_zicsr_zba_zbb_zbs_zca_zfh_xlgpu harness.elf
```

Two Spike mechanics worth knowing:

- The extension must be named in the ISA string as `_xlgpu`. Spike's
  ISA parser strips the `x` prefix and calls
  `find_extension("lgpu")` (`riscv/extensions.cc`), so the library is
  named `liblgpu.so` and the extension registers itself as `lgpu`.
  `--extension=` is for RoCC accelerators and does not instantiate a
  plain `extension_t`.
- Bare-metal code must set `mstatus.FS` before executing FP
  instructions (Spike resets with FS=Off); `start.S` does this and
  installs an mtvec handler that exits via tohost with code 0xEE on
  any trap, so failures are fast instead of hangs.

## Extlib design (`xlgpu.cc`)

Encodings and CSR addresses are transcribed once from the single
source of truth `/Local/chenpeng/lgpu/isa/lgpu_isa.py` (see the header
comment in `xlgpu.cc`).

Instructions (all single-thread semantics):

| Instruction | Encoding | Semantics here |
|---|---|---|
| setrecon | custom-0, funct7=0x00, offset in bits [24:12] | no-op (no divergence in one thread) |
| kill | custom-0, funct7=0x03, funct3=0 (`0x0600000B`) | sets a dead flag; later rtwrite/zwrite side effects are suppressed, data flow continues (deferred-kill shape) |
| endpgm | custom-0, funct7=0x03, funct3=1 (`0x0600100B`) | returns control to the address in `ra` (see gap note) |
| rtwrite | custom-1, funct7=0x02, funct3=0 | captures {rt index from the rs1 x-register, r/g/b/a f32 bit patterns from the 4 consecutive f-registers starting at the rd field} |
| zwrite | custom-1, funct7=0x02, funct3=1 | captures the depth f32 bit pattern from the rd-field f-register |

CSRs: all §4 identity/graphics/config CSRs from `lgpu_isa.py`
(0x8C0–0x8E2) are implemented as read-only constant CSRs returning
lane-0 values (laneid/pix.x/pix.y/tid/warpid/... = 0, wgsize.x = 32,
warpwidth = 32, facing = 1). Reads never trap.

Capture mechanism (primary): the harness programs a guest-memory
capture address through the harness-only writable CSR
`lgpu.capture` (0x8F0 — **not** part of the ISA CSR map). rtwrite /
zwrite / kill / endpgm update a record there:

```
+0  u32 rtwrite_count    +4  u32 rt index
+8  u32 r bits           +12 u32 g bits
+16 u32 b bits           +20 u32 a bits
+24 u32 zwrite_count     +28 u32 depth bits
+32 u32 dead (kill seen) +36 u32 endpgm_count
```

The extlib also prints one structured `XLgpu ...` line per event to
stdout, which `run_differential.sh` shows verbatim.

### Semantic gaps vs the warp ISA

- **endpgm returns via `ra`** instead of halting the hart, so the
  harness regains control, checks the capture, and exits via tohost
  with a verdict code. In the ISA, endpgm retires the thread; the
  observable difference is confined to the harness boundary.
- **kill is state-only**: in a warp, killed lanes keep feeding quad
  data flow until the stamp retires; here the single thread's later
  side effects are suppressed and execution continues — sufficient
  for the S1 binaries (which never kill) and for the harness's
  suppression check.
- **Warp collectives are out of scope by design** (bring-up plan §0):
  no other Xlgpu instructions are decoded, so they trap as illegal
  instruction (the harness mtvec handler turns that into exit 0xEE).
- pix.x/pix.y are the lane-0 stamp-origin values (0,0); per-lane
  stamp geometry is a Mesa-sim/FL concern, not Spike's.

## Harness (`harness.c`)

Runs one lane-0 thread of each S1 binary under its §9 entry contract:

- FS: a0 → param block {1.0, 0.0, 1.0, 1.0}; expects exactly one
  rtwrite, rt=0, (r,g,b,a) bits (0x3F800000, 0x00000000, 0x3F800000,
  0x3F800000) — the constant magenta the Mesa sim committed for every
  covered pixel in S1. Also re-reads pix.x/pix.y/laneid and requires 0.
- VS: a1 → record {pos (0.25, -0.5, 0.0, 1.0), color (0.125, 0.5,
  0.875, 1.0)}, a2 → output, a3 = 32; expects the 32 output bytes to
  equal the input bit-for-bit (the S1 passthrough).
- Plus a zwrite capture check (depth bits 0x3F000000) and a kill
  suppression check. Exit code is a bitmask of failed checks (see the
  header comment in `harness.c`); 0 = pass.

## Directed base-ISA tests (`directed.c`)

One ELF per group (`-DGROUP=1..10`: I, M, A, F, D, Zba, Zbb, Zbs,
Zca, Zfh), each self-checking with hand-verified expectations and
exiting `group*100 + subcase` on mismatch. The Zca group emits real
16-bit encodings (visible in objdump: c.sd `0xe004`, c.ld `0x6008`,
c.addi `0x028d`); the Zfh group checks flh/fsh/fadd.h against
hand-checked half bit patterns (1.5=0x3E00, 2.25=0x4080, 3.75=0x4380).
These complement the riscv-tests binaries run in the S2 report.
