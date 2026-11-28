// M6: batched matrix-vector product over quantized (or f32) weights, with optional MoE
// expert indirection (ggml mul_mat_id). Included by gemv_q_{f32,q4k,q6k}.comp.
//
//   for each column c (gl_WorkGroupID.y):   y[c, :] = W[e(c)] · x[c / x_div, :]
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
layout(set = 0, binding = 2) writeonly buffer Y { float y[]; };
layout(set = 0, binding = 3) readonly buffer Ids { uint ids[]; };

layout(push_constant) uniform Push {
    uint n;
    uint k;
    uint x_div;
    uint use_ids;
};

#include "quant.glsl"

void main() {
    const uint c = gl_WorkGroupID.y;
    const uint nb = k / QK;
    const uint expert = use_ids != 0u ? ids[c] : 0u;
    const uint xbase = (c / x_div) * k;
    const uint row0 = (gl_WorkGroupID.x * (WG_SIZE / 32u) + gl_SubgroupID) * ROWS;
    const uint lane = gl_SubgroupInvocationID;

    float acc[ROWS];
    for (uint r = 0; r < ROWS; ++r) {
        acc[r] = 0.0;
    }
    float v[8];
    float xv[8];
    for (uint b = 0; b < nb; ++b) {
        for (uint i = 0; i < 8u; ++i) {
            xv[i] = x[xbase + b * QK + dq_index(lane, i)];
        }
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
    for (uint r = 0; r < ROWS; ++r) {
        const float s = subgroupAdd(acc[r]);
        if (subgroupElect() && row0 + r < n) {
            y[c * n + row0 + r] = s;
        }
    }
}
