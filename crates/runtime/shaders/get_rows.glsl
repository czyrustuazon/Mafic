// M6: embedding lookup (ggml get_rows): out[t, :] = dequant(W[ids[t], :]), f32 out.
// Included by get_rows_{f32,q4k,q6k}.comp. Workgroup = one 32-lane subgroup = one
// 256-element block: gl_WorkGroupID.x = block within the row, .y = token.

layout(local_size_x = 32) in;

layout(set = 0, binding = 0) readonly buffer W { uint wq[]; };
layout(set = 0, binding = 1) readonly buffer Ids { uint ids[]; };
layout(set = 0, binding = 2) writeonly buffer Out { float outv[]; };

layout(push_constant) uniform Push { uint k; };

#include "quant.glsl"

void main() {
    const uint t = gl_WorkGroupID.y;
    const uint b = gl_WorkGroupID.x;
    const uint lane = gl_LocalInvocationID.x;
    const uint nb = k / QK;
    float v[8];
    dq(ids[t] * nb + b, lane, v);
    for (uint i = 0; i < 8u; ++i) {
        outv[t * k + b * QK + dq_index(lane, i)] = v[i];
    }
}
