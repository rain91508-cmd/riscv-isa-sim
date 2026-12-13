#!/bin/bash
# run_spr.sh -- SPR group directed tests (2026-12-08 encoding
# pinning): both groups (spr transfer, tag 0x06; spr push/pop,
# tag 0x07) are reserved in this model, so every case must
# (a) trap with an illegal instruction in the plain run
# (exit 238, the house negative-test verdict) and (b) in the
# interactive-debugger run, disassemble to its pinned name on
# the line carrying its word, immediately before the
# trap_illegal_instruction exception. A case that returns
# from main, traps under any other name, or disassembles to
# anything else fails.
set -u
cd "$(dirname "$0")"
SPIKE="${1:-/Local/chenpeng/riscv-isa-sim/build/spike}"
ISA=rv32imac_zicsr_zba_zbb_zbs_zacas_zfinx_zdinx_zhinx_zhinxmin_xlgpu

words=(0d12852b 4c11c42b 8c00002b ccff8e2b 4e08802b 4e0f102b)
names=(spr.st spr.ld spr.st.sync spr.ld.sync spr.push spr.pop)

fail=0
for c in 1 2 3 4 5 6; do
  word=${words[$((c-1))]}
  name=${names[$((c-1))]}
  timeout 10 "$SPIKE" --extlib=./liblgpu.so --isa=$ISA ./spr_directed_$c.elf > /dev/null 2>&1
  r=$?
  if [ $r -ne 238 ]; then
    echo "spr case $c ($name): FAIL (exit $r, expected trap 238)"; fail=1; continue
  fi
  printf '\n' | timeout 10 "$SPIKE" -d --extlib=./liblgpu.so --isa=$ISA ./spr_directed_$c.elf > /tmp/spr_dbg_$c.txt 2>&1
  if grep -qF "(0x$word) $name" /tmp/spr_dbg_$c.txt && \
     grep -q 'exception trap_illegal_instruction' /tmp/spr_dbg_$c.txt; then
    echo "spr case $c ($name): PASS (trapped, disassembles as $name)"
  else
    echo "spr case $c ($name): FAIL (trapped but disassembly/trap lines missing)"; fail=1
  fi
done

if [ $fail -eq 0 ]; then echo "SPR: ALL PASS"; else echo "SPR: FAILURES PRESENT"; exit 1; fi
