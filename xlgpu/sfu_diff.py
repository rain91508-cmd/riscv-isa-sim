#!/usr/bin/env python3
"""sfu_diff.py -- S5 SFU differential: extlib stdout vs sfu_ref.py.

Parses the "XLgpu sfu.<op> in=0x........ out=0x........" lines from a
Spike run of sfu_harness.elf and compares every result bit-for-bit
against /Local/chenpeng/lgpu/tools/sfu_ref.py. sin/cos inputs with
|bits| > f32(pi) are outside the instruction's specified domain
[-pi, pi]; sfu_ref.py still defines a result there (its fold computes
y = PI - a, which goes negative, and the same f32 steps follow), and
the extlib mirrors those steps, so those inputs are compared too but
tallied separately. Exit 0 iff every compared case is bit-exact.
"""
import re
import sys

sys.path.insert(0, "/Local/chenpeng/lgpu/tools")
import sfu_ref  # noqa: E402

LINE = re.compile(r"XLgpu sfu\.(\S+) in=0x([0-9a-fA-F]{8}) out=0x([0-9a-fA-F]{8})")
PI_BITS = 0x40490FDB
NAME2REF = {
    "rcp": ("sfu.rcp", sfu_ref.rcp),
    "rsqrt": ("sfu.rsqrt", sfu_ref.rsqrt),
    "sqrt.approx": ("sfu.sqrt.approx", sfu_ref.sqrt_approx),
    "sin": ("sfu.sin", sfu_ref.sin),
    "cos": ("sfu.cos", sfu_ref.cos),
    "exp2": ("sfu.exp2", sfu_ref.exp2),
    "log2": ("sfu.log2", sfu_ref.log2),
}


def main(path):
    counts = {}   # (op, group) -> [exact, total]
    mismatches = []
    seen_ops = []
    with open(path) as f:
        for line in f:
            m = LINE.search(line)
            if not m:
                continue
            name, in_s, out_s = m.group(1), m.group(2), m.group(3)
            inb, outb = int(in_s, 16), int(out_s, 16)
            full, fn = NAME2REF[name]
            if full not in seen_ops:
                seen_ops.append(full)
            group = "in-domain"
            if name in ("sin", "cos") and (inb & 0x7FFFFFFF) > PI_BITS:
                group = "OUT-OF-DOMAIN"
            try:
                ref = fn(inb)
            except ValueError:
                # sfu_ref.py's Fraction emulation raises on non-finite
                # intermediates: for sin/cos far outside the domain
                # (e.g. FLT_MAX) the fold's t = y*y overflows to +inf
                # and the reference defines no result. Tally apart,
                # excluded from the bit-exact totals.
                c = counts.setdefault((full, "REF-UNDEFINED"), [0, 0])
                c[1] += 1
                print("REF-UNDEFINED %s in=0x%08x extlib=0x%08x "
                      "(sfu_ref.py raises ValueError)" % (full, inb, outb))
                continue
            c = counts.setdefault((full, group), [0, 0])
            c[1] += 1
            if ref == outb:
                c[0] += 1
            else:
                mismatches.append((full, group, inb, outb, ref))
    total_exact = total_all = 0
    for (full, group) in sorted(counts):
        e, t = counts[(full, group)]
        if group == "REF-UNDEFINED":
            print("%s [%s]: %d cases, no reference value" % (full, group, t))
            continue
        total_exact += e
        total_all += t
        print("%s [%s]: %d/%d bit-exact" % (full, group, e, t))
    print("TOTAL: %d/%d bit-exact" % (total_exact, total_all))
    for full, group, inb, outb, ref in mismatches[:50]:
        print("MISMATCH %s [%s] in=0x%08x extlib=0x%08x ref=0x%08x"
              % (full, group, inb, outb, ref))
    if len(mismatches) > 50:
        print("... and %d more mismatches" % (len(mismatches) - 50))
    if total_all == 0:
        print("SFU DIFF: NO CASES FOUND")
        return 1
    if mismatches:
        print("SFU DIFF: %d MISMATCHES" % len(mismatches))
        return 1
    if any(g == "REF-UNDEFINED" for (_, g) in counts):
        print("SFU DIFF: note -- REF-UNDEFINED cases have no sfu_ref.py "
              "value (see header); excluded from the bit-exact tally")
    print("SFU DIFF: ALL BIT-EXACT")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/sfu_spike_out.txt"))
