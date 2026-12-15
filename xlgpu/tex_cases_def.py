"""tex_cases_def.py -- shared directed-case + sampler definitions for S3.

Used by tex_gen.py (emits tex_cases.h for the harness) and tex_diff.py
(recomputes expected values from tex_oracle.py). Coordinates are exact
f32 values: texel centers (i+0.5)/dim, midpoints (i+1)/dim, quarter
points (i+0.75)/dim etc. -- all dyadic rationals, exact in float32, so
LINEAR weights are exactly 0, 0.25, 0.5 or 0.75.
"""
import sys
sys.path.insert(0, '/Local/chenpeng/riscv-isa-sim/xlgpu')
from tex_oracle import f32

REPEAT, CLAMP_EDGE = 0, 2
NEAREST, LINEAR = 0, 1
MIP_N, MIP_L, MIP_NONE = 0, 1, 2

def _samp(wrap, minf, magf, mipf, bias=0.0, minlod=0, maxlod=128):
    return dict(wrap_s=wrap, wrap_t=wrap, wrap_r=wrap, min_filter=minf,
                mag_filter=magf, mip_filter=mipf, lod_bias=f32(bias),
                min_lod_x16=minlod, max_lod_x16=maxlod)

SAMPLERS = [
    _samp(REPEAT, NEAREST, NEAREST, MIP_N),                    # 0
    _samp(REPEAT, LINEAR, LINEAR, MIP_L),                      # 1 trilinear
    _samp(CLAMP_EDGE, NEAREST, LINEAR, MIP_N),                 # 2
    _samp(CLAMP_EDGE, NEAREST, NEAREST, MIP_NONE),             # 3
    _samp(CLAMP_EDGE, LINEAR, LINEAR, MIP_N),                  # 4
    _samp(REPEAT, LINEAR, LINEAR, MIP_N, bias=1.0),            # 5 bias +1
    _samp(REPEAT, NEAREST, NEAREST, MIP_N, minlod=32, maxlod=32),  # 6 clamp lod=2
]

def ctr(i, dim):
    return (i + 0.5) / dim

# (name, is_lod, sampler_idx, u, v, lod[, minlod]) -- the optional
# 7th field stages the min-lod operand under the aux MINLOD flag
# (ruling, 2026-12-14): slot 2 for sample, slot 3 for sample.lod.
CASES = [
    ("nn_center_10_20",      0, 0, ctr(10, 256), ctr(20, 256), 0.0),
    ("nn_center_100_37",     0, 0, ctr(100, 256), ctr(37, 256), 0.0),
    ("nn_center_255_255",    0, 0, ctr(255, 256), ctr(255, 256), 0.0),
    ("nn_center_0_0",        0, 0, ctr(0, 256), ctr(0, 256), 0.0),
    ("nn_lod0_center",       1, 0, ctr(200, 256), ctr(90, 256), 0.0),
    ("nn_lod1_center",       1, 0, ctr(50, 128), ctr(25, 128), 1.0),
    ("nn_lod2_center",       1, 0, ctr(13, 64), ctr(60, 64), 2.0),
    ("nn_lod0.4_to_L0",      1, 0, ctr(33, 256), ctr(44, 256), f32(0.4)),
    ("nn_lod0.6_to_L1",      1, 0, ctr(20, 128), ctr(30, 128), f32(0.6)),
    ("ll_center",            0, 1, ctr(10, 256), ctr(20, 256), 0.0),
    ("ll_midx",              0, 1, 11 / 256, ctr(20, 256), 0.0),
    ("ll_midxy",             0, 1, 11 / 256, 21 / 256, 0.0),
    ("ll_qx25",              0, 1, 10.75 / 256, ctr(20, 256), 0.0),
    ("ll_qx75_qy25",         0, 1, 11.25 / 256, 20.75 / 256, 0.0),
    ("tri_lod1_center",      1, 1, ctr(50, 128), ctr(25, 128), 1.0),
    ("tri_lod0.5",           1, 1, ctr(50, 128), ctr(25, 128), 0.5),
    ("tri_lod1.5",           1, 1, ctr(25, 64), ctr(12, 64), 1.5),
    ("tri_lod2_center",      1, 1, ctr(13, 64), ctr(60, 64), 2.0),
    ("clamp_ll_center",      0, 2, ctr(5, 256), ctr(5, 256), 0.0),
    ("clamp_ll_midx",        0, 2, 6 / 256, ctr(5, 256), 0.0),
    ("clamp_lod1_nn",        1, 2, ctr(50, 128), ctr(25, 128), 1.0),
    ("clamp_lod0.5_mipnn",   1, 2, ctr(50, 128), ctr(25, 128), 0.5),
    ("repeat_nn_u+1",        0, 0, 1.0 + ctr(10, 256), ctr(20, 256), 0.0),
    ("repeat_nn_u-1",        0, 0, ctr(10, 256) - 1.0, ctr(20, 256), 0.0),
    ("repeat_ll_u+1_mid",    0, 1, 1.0 + 11 / 256, ctr(20, 256), 0.0),
    ("repeat_ll_seam_u0",    0, 1, 0.0, ctr(20, 256), 0.0),
    ("clamp_ll_u0",          0, 4, 0.0, ctr(20, 256), 0.0),
    ("clamp_ll_u1",          0, 4, 1.0, ctr(20, 256), 0.0),
    ("clamp_nn_u1v1_none",   0, 3, 1.0, 1.0, 0.0),
    ("clamp_nn_uneg",        0, 3, -0.5, ctr(20, 256), 0.0),
    ("bias_lod0_to_L1",      1, 5, ctr(50, 128), ctr(25, 128), 0.0),
    ("bias_lod0.5_to_L2",    1, 5, ctr(25, 64), ctr(12, 64), 0.5),
    ("lodclamp_0_to_2",      1, 6, ctr(13, 64), ctr(60, 64), 0.0),
    ("lodclamp_5_to_2",      1, 6, ctr(1, 64), ctr(2, 64), 5.0),
    ("tri_lod8_1x1",         1, 1, 0.5, 0.5, 8.0),
    ("repeat_nn_v+1",        0, 0, ctr(10, 256), 1.0 + ctr(20, 256), 0.0),
    ("tri_lod2.5",           1, 1, ctr(6, 32), ctr(30, 32), 2.5),
    ("ll_midy",              0, 1, ctr(10, 256), 21 / 256, 0.0),
    # Min-lod operand cases: the clamp must be LIVE -- each
    # result differs from the same case without the operand
    # (compare ll_center / tri_lod* at the unstaged lod), except
    # minlod_below_noop, whose floor sits under the staged lod
    # and must change nothing.
    ("minlod_lod0_to_L2",    1, 1, ctr(25, 64), ctr(12, 64), 0.0, 2.0),
    ("minlod_sample_to_L1",  0, 1, ctr(50, 128), ctr(25, 128), 0.0, 1.0),
    ("minlod_frac_tri",      1, 1, ctr(50, 128), ctr(25, 128), 0.0, f32(1.5)),
    ("minlod_nn_lod0_to_L2", 1, 0, ctr(13, 64), ctr(60, 64), 0.0, 2.0),
    ("minlod_below_noop",    1, 1, ctr(13, 64), ctr(60, 64), 2.0, 0.5),
]
