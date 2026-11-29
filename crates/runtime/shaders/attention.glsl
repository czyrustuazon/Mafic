// M6: naive causal GQA attention over the KV cache, one workgroup per (token, head).
//
//   q:   [T][H][D]            (already QK-normed + RoPE'd)
//   k,v: [ctx][Hkv][D] cache
//   out: [T][H][D]
//   pos: [T] positions; token t attends to cache positions 0 ..= pos[t]. Reading positions
//   from a buffer (not a push constant) keeps a decode command buffer reusable.
//
// Pass 1 writes scaled scores to `scores[(t*H + h) * ctx + j]` and finds the max; pass 2
// exponentiates and sums; pass 3 forms the weighted sum of V with one thread per output
// dimension (D ≤ WG_SIZE × 4). Scores live in global scratch, so context length is only
// bounded by that buffer. Softmax reductions use subgroup-32 ops plus shared memory.

#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

#include "kv_type.glsl"

layout(constant_id = 0) const uint WG_SIZE = 128;
layout(local_size_x_id = 0) in;

layout(set = 0, binding = 0) readonly buffer Q { float q[]; };
layout(set = 0, binding = 1) readonly buffer K { KV_T kc[]; };
layout(set = 0, binding = 2) readonly buffer V { KV_T vc[]; };
layout(set = 0, binding = 3) writeonly buffer O { float o[]; };
layout(set = 0, binding = 4) buffer S { float scores[]; };
layout(set = 0, binding = 5) readonly buffer P { uint pos[]; };
// Per-row KV base (cache row of position 0 of the row's sequence: seq × ctx).
layout(set = 0, binding = 6) readonly buffer Base { uint kvbase[]; };

layout(push_constant) uniform Push {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint ctx;
    float scale;
};

shared float qs[256];
shared float red[32];

float wg_max(float v) {
    v = subgroupMax(v);
    if (subgroupElect()) {
        red[gl_SubgroupID] = v;
    }
    barrier();
    float m = red[0];
    for (uint s = 1; s < gl_NumSubgroups; ++s) {
        m = max(m, red[s]);
    }
    barrier();
    return m;
}

float wg_sum(float v) {
    v = subgroupAdd(v);
    if (subgroupElect()) {
        red[gl_SubgroupID] = v;
    }
    barrier();
    float s = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; ++i) {
        s += red[i];
    }
    barrier();
    return s;
}

void main() {
    const uint row = gl_WorkGroupID.x; // t * H + h
    const uint t = row / n_heads;
    const uint h = row % n_heads;
    const uint g = h / (n_heads / n_kv_heads);
    const uint tid = gl_LocalInvocationID.x;
    const uint n_kv = pos[t] + 1u;
    const uint base = kvbase[t];
    const uint kv_stride = n_kv_heads * head_dim;
    const uint sbase = row * ctx;

    for (uint d = tid; d < head_dim; d += WG_SIZE) {
        qs[d] = q[row * head_dim + d];
    }
    barrier();

    float m = -3.402823e38;
    for (uint j = tid; j < n_kv; j += WG_SIZE) {
        const uint kb = (base + j) * kv_stride + g * head_dim;
        float s = 0.0;
        for (uint d = 0; d < head_dim; ++d) {
            s = fma(qs[d], float(kc[kb + d]), s);
        }
        s *= scale;
        scores[sbase + j] = s;
        m = max(m, s);
    }
    m = wg_max(m);

    float l = 0.0;
    for (uint j = tid; j < n_kv; j += WG_SIZE) {
        const float p = exp(scores[sbase + j] - m);
        scores[sbase + j] = p;
        l += p;
    }
    l = wg_sum(l);
    memoryBarrierBuffer();
    barrier();

    const float inv = 1.0 / l;
    for (uint d = tid; d < head_dim; d += WG_SIZE) {
        float acc = 0.0;
        for (uint j = 0; j < n_kv; ++j) {
            acc = fma(scores[sbase + j], float(vc[(base + j) * kv_stride + g * head_dim + d]), acc);
        }
        o[row * head_dim + d] = acc * inv;
    }
}
