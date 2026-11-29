// M6: batched matrix-vector product over quantized (or f32) weights, with optional MoE
// expert indirection (ggml mul_mat_id). Included by gemv_q_{f32,q4k,q6k}.comp.
//
//   for each column c (gl_WorkGroupID.y):   y[c, :] (+)= W[e(c)] · xin(x[c / x_div, :])
// (xin: plain, RMS-normed or SwiGLU of a fused gate|up row; see gemv_xin.glsl)
//
// W: [experts][N rows][K] in ggml block layout (row-major, K contiguous); K % 256 == 0.
// e(c) = ids[c] when use_ids != 0, else 0. Dense decode: C = 1. Dense prefill: C = T
// tokens. MoE gate/up: C = T·k slots with x_div = k (each token's slots share its input).
// MoE down: C = T·k with x_div = 1.
//
// One 32-lane subgroup owns ROWS rows; per 256-element block each lane decodes 8 values.

#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(constant_id = 0) const uint WG_SIZE = 128;
layout(constant_id = 1) const uint ROWS = 1;
layout(local_size_x_id = 0) in;

layout(set = 0, binding = 0) readonly buffer W { uint wq[]; };
layout(set = 0, binding = 1) readonly buffer X { float x[]; };
layout(set = 0, binding = 2) buffer Y { float y[]; };
layout(set = 0, binding = 3) readonly buffer Ids { uint ids[]; };
layout(set = 0, binding = 4) readonly buffer G { float g[]; }; // XIN_RMSNORM weight [k]
layout(set = 0, binding = 5) readonly buffer Map { uint emap[]; }; // emap.glsl

layout(push_constant) uniform Push {
    uint n;
    uint k;
    uint x_div;
    uint use_ids;
    uint accumulate; // y += W·x instead of y = W·x (fused residual add)
    uint xmode;      // XIN_* (gemv_xin.glsl)
    float eps;       // XIN_RMSNORM
    uint use_map;    // emap.glsl pass (with use_ids)
};

#include "quant.glsl"
#include "gemv_xin.glsl"
#include "emap.glsl"

// x staged through shared memory in chunks of XCHUNK values: each x value is loaded (and
// transformed) once per workgroup instead of once per subgroup.
const uint XCHUNK = 2048;
shared float xs[XCHUNK];
shared float red[32];

void main() {
    const uint c = gl_WorkGroupID.y;
    const uint nb = k / QK;
    uint expert = 0u;
    if (use_ids != 0u && !emap_lookup(ids[c], expert)) {
        return; // the other residency pass owns this column (uniform)
    }
    // XIN_SWIGLU reads [gate | up] rows of 2k floats.
    const uint xbase = (c / x_div) * (xmode == XIN_SWIGLU ? 2u * k : k);
    const uint row0 = (gl_WorkGroupID.x * (WG_SIZE / 32u) + gl_SubgroupID) * ROWS;
    const uint lane = gl_SubgroupInvocationID;
    const uint tid = gl_LocalInvocationID.x;

    float acc[ROWS];
    for (uint r = 0; r < ROWS; ++r) {
        acc[r] = 0.0;
    }
    float v[8];
    float xv[8];
    float ssq = 0.0; // Σx² over the values this thread staged
    for (uint k0 = 0; k0 < k; k0 += XCHUNK) {
        const uint kc = min(XCHUNK, k - k0);
        barrier(); // the previous chunk's readers are done
        for (uint i = tid; i < kc; i += WG_SIZE) {
            const uint xi = k0 + i;
            const float a = x[xbase + xi];
            float val = a;
            if (xmode == XIN_SWIGLU) {
                val = a / (1.0 + exp(-a)) * x[xbase + k + xi];
            } else if (xmode == XIN_RMSNORM) {
                ssq = fma(a, a, ssq);
                val = a * g[xi];
            }
            xs[i] = val;
        }
        barrier();
        for (uint bl = 0; bl < kc / QK; ++bl) {
            for (uint i = 0; i < 8u; ++i) {
                xv[i] = xs[bl * QK + dq_index(lane, i)];
            }
            const uint b = k0 / QK + bl;
            for (uint r = 0; r < ROWS; ++r) {
                const uint row = row0 + r;
                if (row < n) {
                    dq((expert * n + row) * nb + b, lane, v);
                    float s = 0.0;
                    for (uint i = 0; i < 8u; ++i) {
                        s = fma(v[i], xv[i], s);
                    }
                    acc[r] += s;
                }
            }
        }
    }
    float rs = 1.0;
    if (xmode == XIN_RMSNORM) {
        const float s = subgroupAdd(ssq);
        if (subgroupElect()) {
            red[gl_SubgroupID] = s;
        }
        barrier();
        float tot = 0.0;
        for (uint i = 0; i < gl_NumSubgroups; ++i) {
            tot += red[i];
        }
        rs = inversesqrt(tot / float(k) + eps);
    }
    for (uint r = 0; r < ROWS; ++r) {
        const float s = subgroupAdd(acc[r]) * rs;
        if (subgroupElect() && row0 + r < n) {
            const uint yi = c * n + row0 + r;
            y[yi] = accumulate != 0u ? y[yi] + s : s;
        }
    }
}
