# Makefile — Xlgpu Spike extlib, harness and directed tests (S2 Part 2).
# Build from the Spike build directory's headers/libs; see README.md.
SPIKE_SRC ?= /Local/chenpeng/riscv-isa-sim
SPIKE_BUILD ?= $(SPIKE_SRC)/build
LLVM_BIN ?= /Local/chenpeng/lavapipe-demo/deps/llvm/bin
CLANG ?= $(LLVM_BIN)/clang
OBJDUMP ?= $(LLVM_BIN)/llvm-objdump
CXX ?= g++

ISA := rv32imac_zicsr_zba_zbb_zbs_zacas_zfinx_zdinx_zhinx_zhinxmin
CFLAGS := --target=riscv32 -march=$(ISA) -mabi=ilp32 -mcmodel=medany -nostdlib -static -fomit-frame-pointer \
          -T link.ld -I. -O2 -Wall

EXTLIB_CXXFLAGS := -std=c++17 -fPIC -O2 -Wall \
  -I$(SPIKE_SRC)/riscv -I$(SPIKE_SRC)/fesvr -I$(SPIKE_SRC)/disasm \
  -I$(SPIKE_SRC)/softfloat -I$(SPIKE_SRC)/fdt -I$(SPIKE_BUILD) \
  -I$(SPIKE_SRC)

all: liblgpu.so harness.elf

liblgpu.so: xlgpu.cc
	$(CXX) $(EXTLIB_CXXFLAGS) -shared -o $@ $< \
	  -L$(SPIKE_BUILD) -Wl,-rpath,$(SPIKE_BUILD)

fs_words.h vs_words.h: $(SPIKE_SRC)/../lgpu/tools/shaders/lgpu_s1_fs.asm
	python3 /Local/chenpeng/lgpu/tools/lgpu_asm.py \
	  /Local/chenpeng/lgpu/tools/shaders/lgpu_s1_fs.asm -o fs_words.h --name lgpu_s1_fs
	python3 /Local/chenpeng/lgpu/tools/lgpu_asm.py \
	  /Local/chenpeng/lgpu/tools/shaders/lgpu_s1_vs.asm -o vs_words.h --name lgpu_s1_vs

harness.elf: harness.c start.S link.ld fs_words.h vs_words.h
	$(CLANG) $(CFLAGS) harness.c start.S -o $@

GROUPS := 1 2 3 4 5 6 7 8 9 10
directed: $(GROUPS:%=directed_%.elf)
directed_%.elf: directed.c start.S link.ld
	$(CLANG) $(CFLAGS) -DGROUP=$* directed.c start.S -o $@

clean:
	rm -f liblgpu.so harness.elf directed_*.elf fs_words.h vs_words.h tex_harness.elf tex_illegal_*.elf tex_cases.h cs_harness.elf cs_cases.h sfu_harness.elf sfu_cases.h stex_directed_*.elf spr_directed_*.elf

# --- S3 tex targets -------------------------------------------------------
TEX_CFLAGS := $(CFLAGS) -I stub_include -I/Local/chenpeng/lgpu/tests/workloads

tex_cases.h: tex_gen.py tex_oracle.py tex_cases_def.py
	python3 tex_gen.py > $@

tex_harness.elf: tex_harness.c start.S link.ld tex_cases.h
	$(CLANG) $(TEX_CFLAGS) tex_harness.c start.S -o $@

tex_illegal_%.elf: tex_illegal.c start.S link.ld
	$(CLANG) $(TEX_CFLAGS) -DCASE=$* tex_illegal.c start.S -o $@

tex: tex_harness.elf tex_illegal_1.elf tex_illegal_2.elf tex_illegal_3.elf

# --- S4 cs targets --------------------------------------------------------
CS_CFLAGS := $(CFLAGS) -I stub_include -I/Local/chenpeng/lgpu/tests/workloads

cs_cases.h: cs_gen.py
	python3 cs_gen.py > $@

cs_harness.elf: cs_harness.c cs_tramp.S start.S link.ld cs_cases.h
	$(CLANG) $(CS_CFLAGS) cs_harness.c cs_tramp.S start.S -o $@

cs: cs_harness.elf

# --- S5 sfu targets -------------------------------------------------------
sfu_cases.h: sfu_gen.py
	python3 sfu_gen.py > $@

sfu_harness.elf: sfu_harness.c start.S link.ld sfu_cases.h
	$(CLANG) $(CFLAGS) sfu_harness.c start.S -o $@

sfu: sfu_harness.elf

# --- setrecon.far directed test (D-ISA-14 reconciliation) ---------------
far_harness.elf: far_harness.c start.S link.ld
	$(CLANG) $(CFLAGS) far_harness.c start.S -o $@

far: far_harness.elf

# --- stex directed tests (2026-12-07 un-reservation) ----------------------
stex_directed_%.elf: stex_directed.c start.S link.ld
	$(CLANG) $(CFLAGS) -DCASE=$* stex_directed.c start.S -o $@

stex: stex_directed_1.elf stex_directed_2.elf stex_directed_3.elf stex_directed_4.elf stex_directed_5.elf

# --- spr directed tests (2026-12-08 encoding pinning) -------------------
spr_directed_%.elf: spr_directed.c start.S link.ld
	$(CLANG) $(CFLAGS) -DCASE=$* spr_directed.c start.S -o $@

spr: spr_directed_1.elf spr_directed_2.elf spr_directed_3.elf spr_directed_4.elf spr_directed_5.elf spr_directed_6.elf spr_directed_7.elf spr_directed_8.elf spr_directed_9.elf spr_directed_10.elf spr_directed_11.elf spr_directed_12.elf spr_directed_13.elf spr_directed_14.elf spr_directed_15.elf spr_directed_16.elf

.PHONY: all directed clean tex cs sfu far stex spr
