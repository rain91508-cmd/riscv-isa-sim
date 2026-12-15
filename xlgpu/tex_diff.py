"""tex_diff.py -- parse Spike stdout from the S3 tex harness run and
compare every extlib result against tex_oracle.py expected values,
bit-exactly. Usage: tex_diff.py < spike_stdout.txt (or argv[1] = file).
"""
import re
import sys

sys.path.insert(0, '/Local/chenpeng/riscv-isa-sim/xlgpu')
from tex_oracle import expected, fbits
from tex_cases_def import SAMPLERS, CASES

LINE = re.compile(
    r'XLgpu tex\.(sample(?:\.lod)?) img=(\d+) samp=(\d+) '
    r'u=0x([0-9a-f]{8}) v=0x([0-9a-f]{8}) lod=0x([0-9a-f]{8}) '
    r'r=0x([0-9a-f]{8}) g=0x([0-9a-f]{8}) b=0x([0-9a-f]{8}) a=0x([0-9a-f]{8})')

def main():
    text = open(sys.argv[1]).read() if len(sys.argv) > 1 else sys.stdin.read()
    got = []
    for m in LINE.finditer(text):
        got.append((m.group(1), int(m.group(3)),
                    int(m.group(4), 16), int(m.group(5), 16), int(m.group(6), 16),
                    [int(m.group(i), 16) for i in (7, 8, 9, 10)]))
    fails = 0
    if len(got) != len(CASES):
        print('COUNT MISMATCH: %d tex lines vs %d cases' % (len(got), len(CASES)))
        fails += 1
    for i, (case, g) in enumerate(zip(CASES, got)):
        case = tuple(case) + (None,) * (7 - len(case))
        name, is_lod, si, u, v, lod, minlod = case
        exp = expected(SAMPLERS[si], u, v, lod, bool(is_lod), minlod)
        ok = (g[0] == ('sample.lod' if is_lod else 'sample')
              and g[1] == si * 16 and g[2] == fbits(u) and g[3] == fbits(v)
              and g[5] == exp)
        if not ok:
            fails += 1
            print('FAIL case %d %s: got %s exp %s' % (
                i, name, ['0x%08x' % x for x in g[5]],
                ['0x%08x' % x for x in exp]))
    print('TEX DIFF: %d/%d cases bit-exact' % (len(CASES) - fails if len(got) == len(CASES) else 0, len(CASES)))
    return 1 if fails else 0

if __name__ == '__main__':
    sys.exit(main())
