// Causal GQA attention for prefill chunks (flash-attention style, scalar FP32).
// Grid: (ceil(T / BQ), n_heads). One workgroup = BQ query tokens × one head.
//
// The query block is staged once; K/V of the head's KV group are walked in BKV-position
// tiles through shared memory, so each tile is read once per BQ queries (the split-KV
// decode kernel re-reads K/V for every query token). Per query row an online softmax
// (m, l) and the output accumulator live in registers: thread (row = tid / 8, part =
// tid % 8) owns dims 16·part .. 16·part+15 of its row. Token t attends to cache rows
// 0 ..= pos[t]; tiles past the block's last position are skipped.
//
//   q: [T][H][D] (QK-normed + RoPE'd), k/v cache: [ctx][Hkv][D], out: [T][H][D], D = 128

#include "kv_type.glsl"

layout(local_size_x = 128) in;

const uint D = 128;
const uint D4 = D / 4u;
const uint BQ = 16;
// KV positions per tile (spec constant 0): 32, or 16 where the ~43 KiB of shared memory at
// 32 does not fit (32 KiB on the Radeon 680M).
layout(constant_id = 0) const uint BKV = 32;

layout(set = 0, binding = 0) readonly buffer Q { vec4 q4[]; };
layout(set = 0, binding = 1) readonly buffer K { KV_T4 k4[]; };
layout(set = 0, binding = 2) readonly buffer V { KV_T4 v4[]; };
layout(set = 0, binding = 3) writeonly buffer O { vec4 o4[]; };
layout(set = 0, binding = 4) readonly buffer Pos { uint pos[]; };
// KV base of the dispatch's sequence (one sequence per dispatch: rows share K/V tiles).
layout(set = 0, binding = 5) readonly buffer Base { uint kvbase[]; };

layout(push_constant) uniform Push {
    uint n_tokens;
    uint n_heads;
    uint n_kv_heads;
    float scale;
};

shared vec4 qs[BQ][D4];
shared vec4 ks[BKV][D4 + 1u]; // +1: rows land in different banks
shared vec4 vs[BKV][D4];
shared float ss[BQ][BKV];
shared uint rowpos[BQ];
shared uint maxpos;

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint t0 = gl_WorkGroupID.x * BQ;
    const uint h = gl_WorkGroupID.y;
    const uint g = h / (n_heads / n_kv_heads);

    for (uint i = tid; i < BQ * D4; i += 128u) {
        const uint r = i / D4, c = i % D4;
        const uint t = t0 + r;
        qs[r][c] = t < n_tokens ? q4[(t * n_heads + h) * D4 + c] * scale : vec4(0.0);
    }
    if (tid < BQ) {
        const uint t = t0 + tid;
        rowpos[tid] = t < n_tokens ? pos[t] : 0u;
    }
    barrier();
    if (tid == 0u) {
        uint mp = 0u;
        for (uint r = 0; r < BQ; ++r) {
            mp = max(mp, rowpos[r]);
        }
        maxpos = mp;
    }
    barrier();
    const uint pmax = maxpos;
    const uint base = kvbase[0];

    const uint row = tid / 8u, part = tid % 8u;
    float m = -1e30, l = 0.0;
    vec4 acc[4];
    for (uint i = 0; i < 4u; ++i) {
        acc[i] = vec4(0.0);
    }

    for (uint j0 = 0; j0 <= pmax; j0 += BKV) {
        barrier(); // previous tile's readers are done
        for (uint i = tid; i < BKV * D4; i += 128u) {
            const uint jj = i / D4, c = i % D4;
            const uint j = j0 + jj;
            const bool ok = j <= pmax;
            ks[jj][c] = ok ? vec4(k4[((base + j) * n_kv_heads + g) * D4 + c]) : vec4(0.0);
            vs[jj][c] = ok ? vec4(v4[((base + j) * n_kv_heads + g) * D4 + c]) : vec4(0.0);
        }
        barrier();
        for (uint i = tid; i < BQ * BKV; i += 128u) {
            const uint r = i / BKV, jj = i % BKV;
            float s = 0.0;
            for (uint c = 0; c < D4; ++c) {
                s += dot(qs[r][c], ks[jj][c]);
            }
            ss[r][jj] = (j0 + jj <= rowpos[r]) ? s : -1e30;
        }
        barrier();
        float mt = m;
        for (uint jj = 0; jj < BKV; ++jj) {
            mt = max(mt, ss[row][jj]);
        }
        const float corr = exp(m - mt);
        l *= corr;
        for (uint i = 0; i < 4u; ++i) {
            acc[i] *= corr;
        }
        for (uint jj = 0; jj < BKV; ++jj) {
            const float p = exp(ss[row][jj] - mt);
            l += p;
            for (uint i = 0; i < 4u; ++i) {
                acc[i] += p * vs[jj][part * 4u + i];
            }
        }
        m = mt;
    }

    const uint t = t0 + row;
    if (t < n_tokens) {
        const float inv = 1.0 / l;
        for (uint i = 0; i < 4u; ++i) {
            o4[(t * n_heads + h) * D4 + part * 4u + i] = acc[i] * inv;
        }
    }
}
