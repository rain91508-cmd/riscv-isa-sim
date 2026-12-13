#!/bin/bash
# run_tex.sh -- S3 tex differential: harness (guest self-check) +
# tex_diff.py (stdout lines vs the independent Python oracle) +
# illegal-instruction negative tests.
set -u
cd "$(dirname "$0")"
SPIKE="${1:-/Local/chenpeng/riscv-isa-sim/build/spike}"
ISA=rv32imac_zicsr_zba_zbb_zbs_zacas_zfinx_zdinx_zhinx_zhinxmin_xlgpu

echo "== tex harness (extlib) =="
"$SPIKE" --extlib=./liblgpu.so --isa=$ISA ./tex_harness.elf > /tmp/tex_spike_out.txt 2>&1
rc=$?
cat /tmp/tex_spike_out.txt
if [ $rc -eq 0 ]; then echo "TEX HARNESS: PASS (exit 0)"; else echo "TEX HARNESS: FAIL (exit $rc = failed case count)"; fi

echo "== tex diff (stdout vs Python oracle) =="
python3 ./tex_diff.py /tmp/tex_spike_out.txt
drc=$?

echo "== tex illegal-instruction tests (expect exit 238) =="
irc=0
for c in 1 2 3; do
  timeout 10 "$SPIKE" --extlib=./liblgpu.so --isa=$ISA ./tex_illegal_$c.elf > /dev/null 2>&1
  r=$?
  if [ $r -eq 238 ]; then echo "illegal case $c: PASS (trapped, exit 238)"; else echo "illegal case $c: FAIL (exit $r)"; irc=1; fi
done

if [ $rc -eq 0 ] && [ $drc -eq 0 ] && [ $irc -eq 0 ]; then echo "TEX S3: ALL PASS"; else echo "TEX S3: FAILURES PRESENT"; exit 1; fi
