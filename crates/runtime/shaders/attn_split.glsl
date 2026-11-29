// Split-KV decode attention, part 1 (flash-decoding). Grid: (kv_heads, splits, T).
//
// One workgroup = one KV head g × one slice of the cache positions for one token. It
// serves all G = n_heads / n_kv_heads query heads that share g, so each K/V row is read
// once for G heads. Each subgroup walks positions j0+sg, j0+sg+nsg, ... ; lane holds dims
// 4·lane .. 4·lane+3 (head_dim = 128), keeps an online softmax (m, l, acc) per head, and
// the subgroups are merged through shared memory. Output per (t, head, split):
//   part[((t·H + h)·S + s)·(D+2) + 0..D) = Σ_j exp(score_j − m)·v_j,   [D] = m,   [D+1] = l
// attn_merge.comp combines the splits. Positions come from `pos` (n_kv = pos[t] + 1), so
// the grid does not depend on the step (reusable decode command buffer).

#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

#include "kv_type.glsl"

layout(local_size_x = 128) in;

const uint D = 128;
const uint MAXG = 8;
const uint NSG = 4; // 128 / 32

layout(set = 0, binding = 0) readonly buffer Q { vec4 q4[]; };
layout(set = 0, binding = 1) readonly buffer K { KV_T4 k4[]; };
layout(set = 0, binding = 2) readonly buffer V { KV_T4 v4[]; };
layout(set = 0, binding = 3) writeonly buffer P { float part[]; };
layout(set = 0, binding = 4) readonly buffer Pos { uint pos[]; };
// Per-row KV base (cache row of position 0 of the row's sequence: seq × ctx).
layout(set = 0, binding = 5) readonly buffer Base { uint kvbase[]; };

layout(push_constant) uniform Push {
    uint n_heads;
    uint n_kv_heads;
    uint splits;
    float scale;
};

shared float s_m[NSG][MAXG];
shared float s_l[NSG][MAXG];
shared vec4 s_acc[NSG][MAXG][32];

void main() {
    const uint g = gl_WorkGroupID.x, s = gl_WorkGroupID.y, t = gl_WorkGroupID.z;
    const uint G = n_heads / n_kv_heads;
    const uint lane = gl_SubgroupInvocationID, sg = gl_SubgroupID;
    const uint n_kv = pos[t] + 1u;
    const uint base = kvbase[t];
    const uint chunk = (n_kv + splits - 1u) / splits;
    const uint j0 = s * chunk;
    const uint j1 = min(n_kv, j0 + chunk);

    vec4 qv[MAXG];
    float m[MAXG], l[MAXG];
    vec4 acc[MAXG];
    for (uint h = 0; h < MAXG; ++h) {
        qv[h] = h < G ? q4[((t * n_heads + g * G + h) * D) / 4u + lane] * scale : vec4(0.0);
        m[h] = -1e30;
        l[h] = 0.0;
        acc[h] = vec4(0.0);
    }
    const uint row4 = n_kv_heads * (D / 4u);
    for (uint j = j0 + sg; j < j1; j += NSG) {
        const vec4 kv = vec4(k4[(base + j) * row4 + g * (D / 4u) + lane]);
        const vec4 vv = vec4(v4[(base + j) * row4 + g * (D / 4u) + lane]);
        for (uint h = 0; h < MAXG; ++h) {
            if (h < G) {
                const float sc = subgroupAdd(dot(qv[h], kv));
                const float mn = max(m[h], sc);
                const float corr = exp(m[h] - mn);
                const float p = exp(sc - mn);
                l[h] = l[h] * corr + p;
                acc[h] = acc[h] * corr + p * vv;
                m[h] = mn;
            }
        }
    }
    for (uint h = 0; h < G; ++h) {
        if (lane == 0u) {
            s_m[sg][h] = m[h];
            s_l[sg][h] = l[h];
        }
        s_acc[sg][h][lane] = acc[h];
    }
    barrier();
    if (sg == 0u) {
        for (uint h = 0; h < G; ++h) {
            float mm = s_m[0][h];
            for (uint i = 1; i < NSG; ++i) {
                mm = max(mm, s_m[i][h]);
            }
            float ll = 0.0;
            vec4 a = vec4(0.0);
            for (uint i = 0; i < NSG; ++i) {
                const float w = exp(s_m[i][h] - mm);
                ll += s_l[i][h] * w;
                a += s_acc[i][h][lane] * w;
            }
            const uint base = ((t * n_heads + g * G + h) * splits + s) * (D + 2u);
            part[base + 4u * lane + 0u] = a.x;
            part[base + 4u * lane + 1u] = a.y;
            part[base + 4u * lane + 2u] = a.z;
            part[base + 4u * lane + 3u] = a.w;
            if (lane == 0u) {
                part[base + D] = mm;
                part[base + D + 1u] = ll;
            }
        }
    }
}
