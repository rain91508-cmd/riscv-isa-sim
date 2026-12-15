"""tex_oracle.py -- INDEPENDENT expected-value oracle for Spike S3 tex tests.

Computes expected RGBA float32 bit patterns for tex.sample /
tex.sample.lod directly from the tex_pattern.h formulas and the S3
sampling rules. Shares NO code with the extlib (C++) or Mesa: the
texture is regenerated here from the pattern formulas, and all float32
arithmetic is done with explicit single-precision rounding (FMA via
exact Fraction arithmetic, round-half-even).

Sampling rules mirrored (gallium lp_bld_sample_soa.c expression order):
  NEAREST REPEAT:  i = floor(u*size) mod size
  NEAREST CLAMP_TO_EDGE: i = clamp(trunc(u*size), 0, size-1)
  LINEAR REPEAT:   x = u*size - 0.5; i0 = floor(x); w = x - i0; wrap mod
  LINEAR CLAMP_TO_EDGE: x = min(u*size, size) - 0.5, then max(x, 0);
                   i0 = floor(x); w = x - i0; i1 = min(i0+1, size-1)
  lerp(w, a, b) = fma(w, b - a, a)         (gallium float lerp = fmuladd)
  bilinear = lerp(wy, lerp(wx, c00, c01), lerp(wx, c10, c11))
  texel value = byte / 255.0f (float32)
LOD: sample -> 0; sample.lod -> lod + lod_bias clamped to
[min_lod_x16/16, max_lod_x16/16]; a staged min-lod operand
(the aux MINLOD flag) then raises the lod floor -- lod =
max(lod, operand) -- applied last, as in gallivm's lod
selector and in xlgpu.cc; level/filter selection as in the
extlib block comment (mag for lod <= 0, mip NONE/NEAREST/LINEAR rules).
"""
import math
import struct
from fractions import Fraction

def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]

def fbits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]

def bits_to_f(b):
    return struct.unpack('<f', struct.pack('<I', b & 0xFFFFFFFF))[0]

def fadd(a, b): return f32(a + b)
def fsub(a, b): return f32(a - b)
def fmul(a, b): return f32(a * b)
def fdiv(a, b): return f32(a / b)

def _frac_to_f32(fr):
    if fr == 0:
        return 0.0
    sign = -1.0 if fr < 0 else 1.0
    fr = abs(fr)
    e = fr.numerator.bit_length() - fr.denominator.bit_length()
    def cmp_pow2(fr, e):
        if e >= 0:
            return fr.numerator - (fr.denominator << e)
        return (fr.numerator << (-e)) - fr.denominator
    while cmp_pow2(fr, e) < 0:
        e -= 1
    while cmp_pow2(fr, e + 1) >= 0:
        e += 1
    shift = (e - 23) if e >= -126 else -149
    if shift >= 0:
        num, den = fr.numerator, fr.denominator << shift
    else:
        num, den = fr.numerator << (-shift), fr.denominator
    q, r = divmod(num, den)
    if 2 * r > den or (2 * r == den and (q & 1)):
        q += 1
    if e >= -126 and q == (1 << 24):
        q >>= 1
        shift += 1
    return sign * math.ldexp(float(q), shift)

def ffma(w, d, a):
    """float32 fused multiply-add: round(w*d + a) once, exactly."""
    return _frac_to_f32(Fraction(w) * Fraction(d) + Fraction(a))

def lerp(w, a, b):
    return ffma(w, fsub(b, a), a)

# --- texture regenerated from tex_pattern.h formulas -----------------------
COL_A = (230, 40, 30)
COL_B = (30, 60, 230)
SIZE = 256
LEVELS = 9

def pixel0(x, y):
    base = COL_B if ((x // 32) + (y // 32)) & 1 else COL_A
    return ((base[0] * (128 + x // 2)) // 255, y, (x + y) // 2, 255)

def _downsample(src, dim):
    dw = dim // 2
    out = bytearray(dw * dw * 4)
    for y in range(dw):
        for x in range(dw):
            for c in range(4):
                a = src[((2 * y) * dim + 2 * x) * 4 + c]
                b = src[((2 * y) * dim + 2 * x + 1) * 4 + c]
                cc = src[((2 * y + 1) * dim + 2 * x) * 4 + c]
                d = src[((2 * y + 1) * dim + 2 * x + 1) * 4 + c]
                out[(y * dw + x) * 4 + c] = (a + b + cc + d + 2) // 4
    return bytes(out)

_LEVEL_CACHE = {}

def level_dim(l):
    d = SIZE >> l
    return d if d else 1

def level_data(l):
    if l not in _LEVEL_CACHE:
        if l == 0:
            buf = bytearray(SIZE * SIZE * 4)
            for y in range(SIZE):
                for x in range(SIZE):
                    buf[(y * SIZE + x) * 4:(y * SIZE + x) * 4 + 4] = bytes(pixel0(x, y))
            _LEVEL_CACHE[0] = bytes(buf)
        else:
            _LEVEL_CACHE[l] = _downsample(level_data(l - 1), level_dim(l - 1))
    return _LEVEL_CACHE[l]

def texel_f(l, x, y, c):
    d = level_dim(l)
    byte = level_data(l)[(y * d + x) * 4 + c]
    return fdiv(float(byte), 255.0)

# --- sampler ----------------------------------------------------------------
WRAP_REPEAT = 0
WRAP_CLAMP_TO_EDGE = 2
FILT_NEAREST = 0
FILT_LINEAR = 1
MIP_NEAREST = 0
MIP_LINEAR = 1
MIP_NONE = 2

def wrap_nearest(u, size, wrap):
    scaled = fmul(u, float(size))
    if wrap == WRAP_REPEAT:
        return math.floor(scaled) % size
    i = int(scaled)  # trunc toward zero (gallium itrunc)
    return max(0, min(i, size - 1))

def linear_axis(u, size, wrap):
    sizef = float(size)
    if wrap == WRAP_REPEAT:
        x = fsub(fmul(u, sizef), 0.5)
        i = math.floor(x)
        w = fsub(x, float(i))
        return i % size, (i + 1) % size, w
    x = fmul(u, sizef)
    x = min(x, sizef)
    x = fsub(x, 0.5)
    x = max(x, 0.0)
    i = math.floor(x)
    w = fsub(x, float(i))
    return i, min(i + 1, size - 1), w

def sample_level(level, filt, samp, u, v):
    d = level_dim(level)
    if filt == FILT_NEAREST:
        x = wrap_nearest(u, d, samp['wrap_s'])
        y = wrap_nearest(v, d, samp['wrap_t'])
        return [texel_f(level, x, y, c) for c in range(4)]
    x0, x1, wx = linear_axis(u, d, samp['wrap_s'])
    y0, y1, wy = linear_axis(v, d, samp['wrap_t'])
    out = []
    for c in range(4):
        c00 = texel_f(level, x0, y0, c)
        c01 = texel_f(level, x1, y0, c)
        c10 = texel_f(level, x0, y1, c)
        c11 = texel_f(level, x1, y1, c)
        out.append(lerp(wy, lerp(wx, c00, c01), lerp(wx, c10, c11)))
    return out

def expected(samp, u, v, lod_in, is_lod, minlod=None):
    """samp: dict with wrap_s/wrap_t/min_filter/mag_filter/mip_filter/
    lod_bias(float)/min_lod_x16/max_lod_x16. u, v, lod_in: f32 values.
    minlod: the staged min-lod operand (f32) or None.
    Returns [r, g, b, a] f32 bit patterns."""
    if not is_lod:
        lod = 0.0
    else:
        lod = fadd(lod_in, samp['lod_bias'])
        lo = fdiv(float(samp['min_lod_x16']), 16.0)
        hi = fdiv(float(samp['max_lod_x16']), 16.0)
        if lod < lo:
            lod = lo
        if lod > hi:
            lod = hi
    if minlod is not None and lod < minlod:
        lod = minlod
    if lod <= 0.0:
        out = sample_level(0, samp['mag_filter'], samp, u, v)
    elif samp['mip_filter'] == MIP_NONE:
        out = sample_level(0, samp['min_filter'], samp, u, v)
    elif samp['mip_filter'] == MIP_NEAREST:
        lvl = max(0, min(math.floor(fadd(lod, 0.5)), LEVELS - 1))
        out = sample_level(lvl, samp['min_filter'], samp, u, v)
    else:
        lc = min(lod, float(LEVELS - 1))
        l0 = math.floor(lc)
        frac = fsub(lc, float(l0))
        l1 = min(l0 + 1, LEVELS - 1)
        c0 = sample_level(l0, samp['min_filter'], samp, u, v)
        c1 = sample_level(l1, samp['min_filter'], samp, u, v)
        out = [lerp(frac, c0[i], c1[i]) for i in range(4)]
    return [fbits(x) for x in out]
