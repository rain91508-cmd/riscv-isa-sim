#!/bin/bash
# run_sfu.sh -- S5 SFU differential: harness (runs every directed case
# on Spike + extlib) + sfu_diff.py (stdout lines vs tools/sfu_ref.py,
# bit-for-bit; sin/cos out-of-domain tallied separately).
set -u
cd "$(dirname "$0")"
SPIKE="${1:-/Local/chenpeng/riscv-isa-sim/build/spike}"
ISA=rv32imac_zicsr_zba_zbb_zbs_zacas_zfinx_zdinx_zhinx_zhinxmin_xlgpu

echo "== sfu harness (extlib) =="
timeout 600 "$SPIKE" --extlib=./liblgpu.so --isa=$ISA ./sfu_harness.elf > /tmp/sfu_spike_out.txt 2>&1
rc=$?
echo "spike exit: $rc (output in /tmp/sfu_spike_out.txt, $(wc -l < /tmp/sfu_spike_out.txt) lines)"
if [ $rc -ne 0 ]; then echo "SFU HARNESS: FAIL (exit $rc)"; exit 1; fi

echo "== sfu diff (stdout vs tools/sfu_ref.py) =="
python3 ./sfu_diff.py /tmp/sfu_spike_out.txt
drc=$?
if [ $drc -eq 0 ]; then echo "SFU S5: ALL PASS"; else echo "SFU S5: FAILURES PRESENT"; exit 1; fi
