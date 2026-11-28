// Prefill GEMM over quantized (or f32) weights, optionally grouped by MoE expert.
// Included by gemm_q_{f32,q4k,q6k}.comp (QTYPE as in quant.glsl).
//
//   dense:    C[r, :] (+)= W · A[r / x_div, :]                     rows r < m
//   grouped:  for each tile (expert e, rows m0 .. m0+BM of e) of the tile list, i < count[e]:
//             s = list[offset[e] + i];   C[s, :] (+)= W[e] · A[s / x_div, :]
//
// W is [experts][N][K] in ggml block layout (K % 256 == 0); A, C are f32 row-major.
// Grouping buffer G (moe_group.comp): [0, E) counts, [E, 2E) offsets, [2E, 2E+S) slot ids,
// [2E+S, ...) tiles (e | m0 << 8, 0xFFFFFFFF after the last). Grid y = the tile capacity.
// Tiling as gemm.glsl: BM×BN tile per workgroup, BK slabs in shared memory (K-major), a
// TM×TN micro-tile per thread; B values are dequantized while staging (dq1).

layout(constant_id = 0) const uint WG_SIZE = 256;
layout(constant_id = 1) const uint BM = 64;
layout(constant_id = 2) const uint BN = 64;
layout(constant_id = 3) const uint BK = 32;
layout(constant_id = 4) const uint TM = 4;
layout(constant_id = 5) const uint TN = 4;
layout(local_size_x_id = 0) in;

layout(set = 0, binding = 0) readonly buffer W { uint wq[]; };
layout(set = 0, binding = 1) readonly buffer A { float a[]; };
layout(set = 0, binding = 2) buffer C { float c[]; };
layout(set = 0, binding = 3) readonly buffer G { uint grp[]; };

layout(push_constant) uniform Push {
    uint m;          // dense: rows; grouped: total slots S
    uint n;
    uint k;
    uint x_div;
    uint grouped;    // 0 dense, else number of experts E
    uint accumulate; // C += instead of C =
};

#include "quant.glsl"

shared float tile_a[BK * BM];
shared float tile_b[BK * BN];
shared uint rows_s[BM]; // C row (slot) of each tile row, or ~0 past the end

// Stage the BN × BK weight slab [n0, n0+BN) × [k0, k0+BK) into tile_b (K-major).
// Q4_K / Q6_K with BK == 32: a slab is one 32-value sub-block per row, so a thread decodes
// 8 consecutive values that share one scale (the generic path decodes per element).
void stage_b(uint tid, uint n0, uint k0, uint e, uint nb) {
#if QTYPE == 12 || QTYPE == 14
    for (uint i = tid; i < BN * 4u; i += WG_SIZE) {
        const uint row = i >> 2, part = i & 3u;
        const uint gn = n0 + row;
        float v[8];
        if (gn < n) {
            const uint blk = (e * n + gn) * nb + k0 / QK;
            const uint sub = (k0 % QK) / 32u; // 0..7
#if QTYPE == 12
            const uint base = blk * 36u;
            const vec2 dm = unpackHalf2x16(wq[base]);
            uint sc, mn;
            q4k_scale_min(base, sub, sc, mn);
            const float d = dm.x * float(sc), mm = dm.y * float(mn);
            // Sub-block `sub`: chunk j = sub/2, low (even) or high (odd) nibbles of qs[32j ..].
            const uint w = base + 4u + (32u * (sub >> 1) + part * 8u) / 4u;
            const uint shift = 4u * (sub & 1u);
            const uint w0 = wq[w], w1 = wq[w + 1u];
            for (uint b = 0; b < 4u; ++b) {
                v[b] = d * float((w0 >> (8u * b + shift)) & 0xFu) - mm;
                v[b + 4u] = d * float((w1 >> (8u * b + shift)) & 0xFu) - mm;
            }
#else
            // Values i = 32·sub + l: half h = sub/4, group g = sub%4, l = part·8 + b.
            const uint b0 = blk * 210u;
            const float d = unpackHalf2x16(q_byte(b0 + 208u) | (q_byte(b0 + 209u) << 8)).x;
            const uint hh = sub >> 2, g = sub & 3u;
            const float s = d * float(q6k_scale(b0, 8u * hh + (part >> 1) + 2u * g));
            for (uint b = 0; b < 8u; ++b) {
                const uint l = part * 8u + b;
                const uint qlb = q_byte(b0 + 64u * hh + l + 32u * (g & 1u));
                const uint lo = (g < 2u) ? (qlb & 0xFu) : (qlb >> 4);
                const uint hi = (q_byte(b0 + 128u + 32u * hh + l) >> (2u * g)) & 3u;
                v[b] = s * float(int(lo | (hi << 4)) - 32);
            }
#endif
        } else {
            for (uint b = 0; b < 8u; ++b) {
                v[b] = 0.0;
            }
        }
        for (uint b = 0; b < 8u; ++b) {
            tile_b[(part * 8u + b) * BN + row] = v[b];
        }
    }
#else
    for (uint i = tid; i < BN * BK; i += WG_SIZE) {
        const uint row = i / BK, kk = i % BK;
        const uint gn = n0 + row, gk = k0 + kk;
        tile_b[kk * BN + row] = gn < n ? dq1((e * n + gn) * nb + gk / QK, gk % QK) : 0.0;
    }
#endif
}

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint tx = tid % (BN / TN);
    const uint ty = tid / (BN / TN);
    // Grouped: gl_WorkGroupID.y indexes the tile list (expert | m0 << 8) written by moe_group.
    const uint tile = grouped != 0u ? grp[2u * grouped + m + gl_WorkGroupID.y] : 0u;
    if (tile == 0xFFFFFFFFu) {
        return; // past the last tile (uniform)
    }
    const uint m0 = grouped != 0u ? (tile >> 8) : gl_WorkGroupID.y * BM;
    const uint n0 = gl_WorkGroupID.x * BN;
    const uint e = grouped != 0u ? (tile & 0xFFu) : 0u;
    const uint rows = grouped != 0u ? grp[e] : m;
    if (m0 >= rows) {
        return; // uniform for the whole workgroup (before any barrier)
    }
    const uint nb = k / QK;
    for (uint i = tid; i < BM; i += WG_SIZE) {
        const uint r = m0 + i;
        rows_s[i] = r < rows ? (grouped != 0u ? grp[2u * grouped + grp[grouped + e] + r] : r) : 0xFFFFFFFFu;
    }
    barrier();

    float acc[TM * TN];
    for (uint i = 0; i < TM * TN; ++i) {
        acc[i] = 0.0;
    }
    float ar[TM];
    float br[TN];

    for (uint k0 = 0; k0 < k; k0 += BK) {
        for (uint i = tid; i < BM * BK; i += WG_SIZE) {
            const uint row = i / BK, kk = i % BK;
            const uint s = rows_s[row];
            tile_a[kk * BM + row] = s != 0xFFFFFFFFu ? a[(s / x_div) * k + k0 + kk] : 0.0;
        }
        stage_b(tid, n0, k0, e, nb);
        barrier();
        for (uint kk = 0; kk < BK; ++kk) {
            for (uint i = 0; i < TM; ++i) {
                ar[i] = tile_a[kk * BM + ty * TM + i];
            }
            for (uint j = 0; j < TN; ++j) {
                br[j] = tile_b[kk * BN + tx * TN + j];
            }
            for (uint i = 0; i < TM; ++i) {
                for (uint j = 0; j < TN; ++j) {
                    acc[i * TN + j] = fma(ar[i], br[j], acc[i * TN + j]);
                }
            }
        }
        barrier();
    }

    for (uint i = 0; i < TM; ++i) {
        const uint s = rows_s[ty * TM + i];
        if (s == 0xFFFFFFFFu) {
            continue;
        }
        for (uint j = 0; j < TN; ++j) {
            const uint gn = n0 + tx * TN + j;
            if (gn < n) {
                const uint ci = s * n + gn;
                c[ci] = accumulate != 0u ? c[ci] + acc[i * TN + j] : acc[i * TN + j];
            }
        }
    }
}
