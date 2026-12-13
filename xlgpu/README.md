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
(`--target=riscv32 -march=rv32imac_zicsr_zba_zbb_zbs_zacas_zfinx_zdinx_zhinx_zhinxmin`,
`-mabi=ilp32`; the base pivoted from RV64IMAFD at Landing 1,
2026-12-12 — FP values live in the x registers, doubles in
even-odd pairs, halves NaN-boxed in the low half).

## Run

```
./run_differential.sh            # harness + all directed groups
```

Harness only:

```
../build/spike --extlib=./liblgpu.so \
    --isa=rv32imac_zicsr_zba_zbb_zbs_zacas_zfinx_zdinx_zhinx_zhinxmin_xlgpu harness.elf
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
| setrecon.far | custom-0, funct7=0x04, 18-bit offset split bits [24:12]/[11:7] (D-ISA-14) | no-op (same handler; directed test: far_harness.elf) |
| kill | custom-0, funct7=0x03, funct3=0 (`0x0600000B`) | sets a dead flag; later rtwrite/zwrite side effects are suppressed, data flow continues (deferred-kill shape) |
| endpgm | custom-0, funct7=0x03, funct3=1 (`0x0600100B`) | returns control to the address in `ra` (see gap note) |
| rtwrite | custom-1, funct7=0x02, funct3=0 | captures {rt index from the rs1 x-register, r/g/b/a f32 bit patterns from the 4 consecutive x-registers starting at the rd field} |
| zwrite | custom-1, funct7=0x02, funct3=1 | captures the depth f32 bit pattern from the rd-field x-register |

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

## S3 tex extension (`tex.sample` / `tex.sample.lod`)

`xlgpu.cc` also decodes the custom-1 tex group
(`(funct7 & 0x1F) == 0x03`, aux must be 0) for funct3 0 (`tex.sample`)
and 1 (`tex.sample.lod`); every other funct3 traps as illegal
instruction, as do out-of-bounds/misaligned handles (D-ISA-13),
non-RGBA8_UNORM formats, non-2D targets, wrap modes other than
REPEAT / CLAMP_TO_EDGE, and a nonzero sampler compare_func.

Launch state: the harness publishes the resident descriptor tables
through harness-only RW CSRs (not ISA CSRs, same pattern as the
0x8F0 capture CSR): 0x8F1/0x8F2 = image table base/bytes,
0x8F3/0x8F4 = sampler table base/bytes. Handles in rs1/rs2 are byte
offsets into those tables; the level-l image descriptor is at
`handle + l*32`.

Sampling is implemented in the extlib as the standalone oracle:
float32 throughout, gallium `lp_bld_sample_soa.c` expression order
(NEAREST: `floor(u*size)` wrapped / `itrunc` + clamp; LINEAR:
`x = u*size - 0.5`, `ifloor` + fract, CLAMP_TO_EDGE pre-clamps to
`[0, size - 0.5]`; float lerp is `fmaf(w, b - a, a)`, gallium's
`lp_build_lerp` = `fmuladd`; texel value = byte / 255.0f).
`tex.sample` uses lod = 0 exactly (single-thread convention: no quad
derivatives exist; no bias/clamp). `tex.sample.lod` adds the sampler
`lod_bias` and clamps to the sampler's min/max LOD (x16 fields).

Tests: `make tex && ./run_tex.sh` builds `tex_harness.elf` (builds
the shared `tex_pattern.h` texture, all 9 levels, plus descriptor
tables in guest memory; 38 directed cases from `tex_cases.h`,
generated by `tex_gen.py` with instruction words from the lgpu repo's
`isa/lgpu_isa.py` `enc_tex`) and three `tex_illegal_*.elf` negative
tests (out-of-bounds handle, funct3=2, misaligned sampler handle --
all must exit 238 via the trap handler). Expected values are computed
independently by `tex_oracle.py` (pure Python, exact float32 FMA via
Fraction arithmetic) and checked twice: inside the guest (exit code =
failed case count) and outside by `tex_diff.py` parsing the extlib's
stdout lines. S3 result: 38/38 bit-exact, 3/3 illegal traps.

This is the same texture generator, descriptor formats, and
gallium-mirrored math the Mesa side uses, so the Spike oracle and the
Mesa quad gate (a separate milestone task) are directly comparable.

The stex group (tag 0x05, the sparse tex forms) mirrors tex's
per-form scope in this model, per the 2026-12-07 un-reservation
ruling: `stex.sample` / `stex.sample.lod` execute through the same
path as their tex counterparts and additionally write the per-lane
residency code to `f[base+4]`; `stex.sample.bias` / `stex.gather` /
`stex.fetch` / `stex.load` trap, as their tex counterparts do. The
descriptor model carries no residency bitmap, so the residency
written is the resident constant 1 (the all-resident convention).
Tests: `make stex && ./run_stex.sh` builds `stex_directed_*.elf`
(cases 1-2 execute and self-check the texel and the residency
writeback; cases 3-5 must exit 238).

The spr groups (transfer tag 0x06, push/pop tag 0x07) are the
SPR redesign's bulk movers for the scratchpad register space,
encoding-pinned 2026-12-08 ahead of Landing 2
(`docs/LGPU_SPR_RV32_Design.md` in the lgpu repo; the bit
layouts are pinned in its `isa/lgpu_isa.py`). This model has
no SPR state: `xlgpu.cc` decodes and disassembles every form
-- `spr.st` / `spr.ld` / `spr.st.sync` / `spr.ld.sync` (told
apart by aux, the funct3 position being mask payload) and
`spr.push` / `spr.pop` (funct3; aux = bank count) -- and
every form traps as an illegal instruction, the iatom
reservation pattern. Tests: `make spr && ./run_spr.sh` builds
`spr_directed_*.elf` (six cases, one per form: each must exit
238 in the plain run and disassemble to its pinned name in
the `spike -d` trace).

## S4 SAXPY compute differential (`cs_harness.c`)

The tid.x/y/z (0x8C1-0x8C3) and wgid.x/y/z (0x8C4-0x8C6) CSRs are
backed by RW launch-state slots in `xlgpu.cc` (same mechanism as the
0x8F1-0x8F4 descriptor-table CSRs, but at the ISA addresses, because
compute kernels read them with csrr): the harness, acting as the CS
launcher, programs the invocation identity before each kernel call.
All other identity CSRs remain constant lane-0 values.

`make cs && ./run_cs.sh` builds `cs_harness.elf`, which runs the Mesa
scalar NIR translator's exact 46-word SAXPY kernel (y = a*x + y,
a = 1.375f, N = 1048576, workgroup 256) one invocation at a time.
`cs_gen.py` generates `cs_cases.h` (gitignored, like `tex_cases.h`)
from the Mesa sim run log's `lp_lgpu: CS words:` line and the golden
`saxpy_out.bin`. The guest mirrors the section-9 launch ABI: param
block qword 32 = push-constant buffer pointer ({a, n}), qword 33 =
descriptor heap pointer (16 B {base, num_elements} descriptors, X at
heap+0, Y at heap+16); `cs_tramp.S` supplies the per-lane stack and
restores sp after endpgm returns via ra. Inputs are the full
1 Mi-element `compute_pattern.h` arrays (streams 1/2), so collateral
damage is checked over every element with position-weighted splitmix
hashes that must move by exactly the one expected element.

Cases: gid 0, 1, 31, 32, 255, 256, 4095, 1048575 (warp-edge,
workgroup-edge, and last-element), plus gid == n == 1048576, whose
bgeu guard must skip the store. S4 result: 8/8 bit-exact against the
golden, guard case clean, zero collateral writes (exit 0).

## S5 SFU extension (`sfu.*`)

`xlgpu.cc` also decodes the custom-0 SFU group: funct7 0x20-0x26
(`sfu.rcp` / `sfu.rsqrt` / `sfu.sqrt.approx` / `sfu.sin` / `sfu.cos` /
`sfu.exp2` / `sfu.log2`), funct3=0, rs2=0, rd/rs1 are x-register
numbers; any other funct7/funct3/rs2 combination on those encodings
traps as illegal instruction. Semantics are the D-ISA-12 contract
algorithms of `/Local/chenpeng/lgpu/docs/SFU_Algorithms.md` exactly
(same iteration counts, scalings, coefficient bit patterns, special
cases, canonical NaN 0x7FC00000), ported from the Mesa interpreter's
verified C helper block in `lp_lgpu_interp.c` and re-verified here
against `tools/sfu_ref.py`.

FTZ/DAZ: the Mesa side found the driver thread's MXCSR FTZ/DAZ bits
silently flushing denormals inside these helpers. Spike's process
does not set FTZ/DAZ (default MXCSR), but the extlib shares the host
process, so `do_sfu` clears FTZ+DAZ for each SFU execution and
restores the caller's MXCSR on exit, exactly as the Mesa side does;
the differential's denormal inputs (smallest/largest denormals for
every op, the log2 denormal band, exp2's denormal-result range) all
pass bit-exact, which is the empirical check on the Spike side.

Tests: `make sfu && ./run_sfu.sh` builds `sfu_harness.elf`, which
executes each op over its generated case array (`sfu_cases.h`, from
`sfu_gen.py`, fixed seed: all special patterns, the doc section-9
worst-case bit patterns, range-boundary values with ULP neighbors,
and >= 4096 pseudo-random in-domain inputs per op; sin/cos also get
256 out-of-domain inputs each, tallied separately by the differ --
outside [-pi, pi] is outside the contract, but sfu_ref.py's fold
still defines the result and the extlib mirrors it, so they are
compared too). The guest writes result bits back to memory; the
extlib's per-case stdout lines are checked bit-for-bit against
`tools/sfu_ref.py` by `sfu_diff.py`. S5 result: see the S5 report;
per-op counts are printed by `sfu_diff.py`.
