#!/bin/bash
# run_stex.sh -- stex group directed tests (2026-12-07
# un-reservation): cases 1-2 execute (stex.sample /
# stex.sample.lod with the residency writeback at f[base+4];
# guest self-check, exit 0 = pass); cases 3-5 are per-form
# negative tests mirroring tex's scope in this model (gather /
# load / sample.bias trap, expect exit 238).
set -u
cd "$(dirname "$0")"
SPIKE="${1:-/Local/chenpeng/riscv-isa-sim/build/spike}"
ISA=rv32imac_zicsr_zba_zbb_zbs_zacas_zfinx_zdinx_zhinx_zhinxmin_xlgpu

fail=0
echo "== stex positive tests (expect exit 0) =="
for c in 1 2; do
  timeout 10 "$SPIKE" --extlib=./liblgpu.so --isa=$ISA ./stex_directed_$c.elf > /tmp/stex_out_$c.txt 2>&1
  r=$?
  cat /tmp/stex_out_$c.txt
  if [ $r -eq 0 ]; then echo "stex case $c: PASS (exit 0)"; else echo "stex case $c: FAIL (exit $r)"; fail=1; fi
done

echo "== stex illegal-instruction tests (expect exit 238) =="
for c in 3 4 5; do
  timeout 10 "$SPIKE" --extlib=./liblgpu.so --isa=$ISA ./stex_directed_$c.elf > /dev/null 2>&1
  r=$?
  if [ $r -eq 238 ]; then echo "stex illegal case $c: PASS (trapped, exit 238)"; else echo "stex illegal case $c: FAIL (exit $r)"; fail=1; fi
done

if [ $fail -eq 0 ]; then echo "STEX: ALL PASS"; else echo "STEX: FAILURES PRESENT"; exit 1; fi
