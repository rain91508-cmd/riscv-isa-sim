# Makefile — Xlgpu Spike extlib, harness and directed tests (S2 Part 2).
# Build from the Spike build directory's headers/libs; see README.md.
SPIKE_SRC ?= /Local/chenpeng/riscv-isa-sim
SPIKE_BUILD ?= $(SPIKE_SRC)/build
LLVM_BIN ?= /Local/chenpeng/lavapipe-demo/deps/llvm/bin
CLANG ?= $(LLVM_BIN)/clang
OBJDUMP ?= $(LLVM_BIN)/llvm-objdump
CXX ?= g++

ISA := rv64imafd_zicsr_zba_zbb_zbs_zca_zfh
CFLAGS := --target=riscv64 -march=$(ISA) -mabi=lp64d -mcmodel=medany -nostdlib -static \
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
	rm -f liblgpu.so harness.elf directed_*.elf fs_words.h vs_words.h

.PHONY: all directed clean
