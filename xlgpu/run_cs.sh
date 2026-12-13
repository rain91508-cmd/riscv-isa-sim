#!/bin/bash
# run_cs.sh -- S4 SAXPY compute differential: the Mesa translator's
# exact 46-word SAXPY kernel on Spike + extlib vs the golden
# saxpy_out.bin, one invocation per tested gid (guest self-checks +
# HTIF result lines; exit code = failed check count).
set -u
cd "$(dirname "$0")"
SPIKE="${1:-/Local/chenpeng/riscv-isa-sim/build/spike}"
ISA=rv32imac_zicsr_zba_zbb_zbs_zacas_zfinx_zdinx_zhinx_zhinxmin_xlgpu

timeout 900 "$SPIKE" --extlib=./liblgpu.so --isa=$ISA ./cs_harness.elf > /tmp/cs_spike_out.txt 2>&1
rc=$?
cat /tmp/cs_spike_out.txt
if [ $rc -eq 0 ]; then echo "CS HARNESS: PASS (exit 0)"; else echo "CS HARNESS: FAIL (exit $rc = failed check count)"; exit 1; fi
