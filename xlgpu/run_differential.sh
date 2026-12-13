#!/bin/bash
# run_differential.sh — the S2 Spike<->Mesa-sim differential on the S1
# shader binaries, plus the directed base-ISA groups.
# Usage: ./run_differential.sh [spike-binary]
set -u
cd "$(dirname "$0")"
SPIKE="${1:-/Local/chenpeng/riscv-isa-sim/build/spike}"
ISA=rv32imac_zicsr_zba_zbb_zbs_zacas_zfinx_zdinx_zhinx_zhinxmin

echo "== harness (FS + VS + zwrite + kill, extlib) =="
out=$("$SPIKE" --extlib=./liblgpu.so --isa=${ISA}_xlgpu ./harness.elf 2>&1)
rc=$?
echo "$out"
if [ $rc -eq 0 ]; then echo "HARNESS: PASS (exit 0)"; else echo "HARNESS: FAIL (exit $rc, bitmask of failed checks — see harness.c)"; fi

echo "== directed base-ISA groups (no extlib) =="
names="1:I 2:M 3:A 4:F 5:D 6:Zba 7:Zbb 8:Zbs 9:Zca 10:Zfh"
for pair in $names; do
  g=${pair%%:*}; n=${pair##*:}
  timeout 10 "$SPIKE" --isa=$ISA ./directed_$g.elf > /dev/null 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then echo "directed $n: PASS"; else echo "directed $n: FAIL (exit $rc)"; fi
done
