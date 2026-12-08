// Fused Qwen3 attention prologue (replaces QK-norm ×2, RoPE ×2 and the KV store):
// one workgroup per (token, head) over n_heads query heads then n_kv_heads key heads.
//   q head: q = rope(rms_norm(q) · qn)                      in place
//   k head: kc[row] = rope(rms_norm(k) · kn); vc[row] = v   (row = kvbase[t] + pos[t])
// NeoX RoPE pairs element i with i + D/2; one thread per pair (head_dim ≤ 128).
// cos/sin from the host f64 table rope[pos][D/2].

#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

#include "kv_type.glsl"

layout(local_size_x = 64) in;

layout(set = 0, binding = 0) buffer Q { float q[]; };
layout(set = 0, binding = 1) readonly buffer K { float k[]; };
layout(set = 0, binding = 2) readonly buffer V { float v[]; };
layout(set = 0, binding = 3) readonly buffer QN { float qn[]; };
layout(set = 0, binding = 4) readonly buffer KN { float kn[]; };
layout(set = 0, binding = 5) readonly buffer Table { vec2 cs[]; };
layout(set = 0, binding = 6) readonly buffer Pos { uint pos[]; };
layout(set = 0, binding = 7) writeonly buffer KC { KV_T kc[]; };
layout(set = 0, binding = 8) writeonly buffer VC { KV_T vc[]; };
// Per-row KV base (cache row of position 0 of the row's sequence: seq × ctx).
layout(set = 0, binding = 9) readonly buffer Base { uint kvbase[]; };

layout(push_constant) uniform Push {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float eps;
};

shared float partial[2];

void main() {
    const uint nh = n_heads + n_kv_heads;
    const uint t = gl_WorkGroupID.x / nh;
    const uint hh = gl_WorkGroupID.x % nh;
    const uint half_dim = head_dim / 2u;
    const uint i = gl_LocalInvocationID.x;
    const bool is_q = hh < n_heads;
    const uint kh = hh - n_heads;
    const uint src = is_q ? (t * n_heads + hh) * head_dim : (t * n_kv_heads + kh) * head_dim;

    float a = 0.0, b = 0.0;
    if (i < half_dim) {
        a = is_q ? q[src + i] : k[src + i];
        b = is_q ? q[src + i + half_dim] : k[src + i + half_dim];
    }
    float ss = subgroupAdd(a * a + b * b);
    if (subgroupElect()) {
        partial[gl_SubgroupID] = ss;
    }
    barrier();
    ss = partial[0] + (gl_NumSubgroups > 1u ? partial[1] : 0.0);
    const float scale = inversesqrt(ss / float(head_dim) + eps);
    if (i < half_dim) {
        const float wa = is_q ? qn[i] : kn[i];
        const float wb = is_q ? qn[i + half_dim] : kn[i + half_dim];
        a = a * scale * wa;
        b = b * scale * wb;
        const uint p = pos[t];
        const vec2 c = cs[p * half_dim + i];
        const float ra = a * c.x - b * c.y;
        const float rb = a * c.y + b * c.x;
        if (is_q) {
            q[src + i] = ra;
            q[src + i + half_dim] = rb;
        } else {
            const uint dst = ((kvbase[t] + p) * n_kv_heads + kh) * head_dim;
            kc[dst + i] = KV_ST(ra);
            kc[dst + i + half_dim] = KV_ST(rb);
            vc[dst + i] = KV_ST(v[src + i]);
            vc[dst + i + half_dim] = KV_ST(v[src + i + half_dim]);
        }
    }
}
