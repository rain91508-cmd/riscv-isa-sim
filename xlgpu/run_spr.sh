#!/bin/bash
# run_spr.sh -- SPR + descriptor-query directed tests (Landing 3
# window mapping): cases 1-6, 8-10 and 13-16 execute and
# self-check (exit 0 = pass); cases 7, 11 and 12 are
# negative tests that must trap with an illegal instruction
# (exit 238, the house negative-test verdict). Three
# disassembly spot-checks confirm the new words decode to
# their pinned names (spr.map in case 2, spr.map.sync in
# case 3, dquery.size in case 10).
set -u
cd "$(dirname "$0")"
SPIKE="${1:-/Local/chenpeng/riscv-isa-sim/build/spike}"
ISA=rv32imac_zicsr_zba_zbb_zbs_zacas_zfinx_zdinx_zhinx_zhinxmin_xlgpu

fail=0
echo "== spr positive tests (expect exit 0) =="
for c in 1 2 3 4 5 6 8 9 10 13 14 15 16; do
  timeout 10 "$SPIKE" --extlib=./liblgpu.so --isa=$ISA ./spr_directed_$c.elf > /tmp/spr_out_$c.txt 2>&1
  r=$?
  if [ $r -eq 0 ]; then
    echo "spr case $c: PASS (exit 0)"
  else
    echo "spr case $c: FAIL (exit $r)"; cat /tmp/spr_out_$c.txt; fail=1
  fi
done

echo "== spr illegal-instruction tests (expect exit 238) =="
for c in 7 11 12; do
  timeout 10 "$SPIKE" --extlib=./liblgpu.so --isa=$ISA ./spr_directed_$c.elf > /dev/null 2>&1
  r=$?
  if [ $r -eq 238 ]; then
    echo "spr illegal case $c: PASS (trapped, exit 238)"
  else
    echo "spr illegal case $c: FAIL (exit $r)"; fail=1
  fi
done

echo "== disassembly spot-checks =="
printf '\n' | timeout 10 "$SPIKE" -d --extlib=./liblgpu.so --isa=$ISA ./spr_directed_2.elf > /tmp/spr_dbg_2.txt 2>&1
if grep -qF "(0x0c01802b) spr.map" /tmp/spr_dbg_2.txt; then
  echo "disasm spr.map: PASS"
else
  echo "disasm spr.map: FAIL"; fail=1
fi
printf '\n' | timeout 10 "$SPIKE" -d --extlib=./liblgpu.so --isa=$ISA ./spr_directed_3.elf > /tmp/spr_dbg_3.txt 2>&1
if grep -qF "(0x4c02802b) spr.map.sync" /tmp/spr_dbg_3.txt; then
  echo "disasm spr.map.sync: PASS"
else
  echo "disasm spr.map.sync: FAIL"; fail=1
fi
printf '\n' | timeout 10 "$SPIKE" -d --extlib=./liblgpu.so --isa=$ISA ./spr_directed_10.elf > /tmp/spr_dbg_10.txt 2>&1
if grep -qF "(0x11c30f2b) dquery.size" /tmp/spr_dbg_10.txt; then
  echo "disasm dquery.size: PASS"
else
  echo "disasm dquery.size: FAIL"; fail=1
fi

if [ $fail -eq 0 ]; then echo "SPR: ALL PASS"; else echo "SPR: FAILURES PRESENT"; exit 1; fi
