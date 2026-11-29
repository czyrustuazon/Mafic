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
layout(set = 0, binding = 4) readonly buffer Map { uint emap[]; }; // emap.glsl

layout(push_constant) uniform Push {
    uint m;          // dense: rows; grouped: total slots S
    uint n;
    uint k;
    uint x_div;
    uint grouped;    // 0 dense, else number of experts E
    uint accumulate; // C += instead of C =
    uint use_map;    // emap.glsl pass (grouped only)
};

#include "quant.glsl"
#include "emap.glsl"

shared float tile_a[BK * BM];
shared float tile_b[BK * BN];
shared uint rows_s[BM]; // C row (slot) of each tile row, or ~0 past the end

// Tile layout for gemm_stage_b.glsl: K-major (row, kk) at [kk * BN + row].
void put_b(uint row, uint kk, float v) {
    tile_b[kk * BN + row] = v;
}
#include "gemm_stage_b.glsl"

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
    uint ew = 0u; // e's index in the bound weights
    if (grouped != 0u && !emap_lookup(e, ew)) {
        return; // the other residency pass owns this expert (uniform)
    }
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
        stage_b(tid, n0, k0, ew, nb);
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
