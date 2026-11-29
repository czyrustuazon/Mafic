// Prefill GEMM on tensor cores (VK_KHR_cooperative_matrix, f16 × f16 → f32, 16×16×16).
// Same interface and semantics as gemm_q.glsl (dense or MoE-grouped via the tile list;
// optional accumulate). Included by gemm_qcm_{f32,q4k,q6k}.comp.
//
// Workgroup = 8 subgroups computing a BM × BN tile of C (64 × 128 dense, 32 × 128 grouped:
// MoE experts see ~BM rows each); subgroup s owns the
// (BM/2) × 32 block (s / 4, s % 4) as FM × 2 accumulator matrices. Per BK = 32 slab, A
// (activations, f32 → f16) and B (weights, dequantized → f16 by gemm_stage_b.glsl) are
// staged in shared memory and fed to coopMatMulAdd; accumulation stays f32. The result goes
// through shared memory so rows can be scattered (grouped) or accumulated.

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require

const uint WG_SIZE = 256;
#ifndef CM_BM
#define CM_BM 64
#endif
const uint BM = CM_BM;      // 64 dense, 32 grouped (gemm_qcm_g_*)
const uint FM = CM_BM / 32; // 16-row fragments per subgroup
const uint BN = 128;
const uint BK = 32;
layout(local_size_x = 256) in;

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

shared float16_t ta[BM * BK]; // A tile, row-major (m, kk) at [m * BK + kk]
shared float16_t tb[BN * BK]; // B tile, (n, kk) at [n * BK + kk] (= column-major K × N)
shared float tc[BM * BN];     // C tile, row-major
shared uint rows_s[BM];

void put_b(uint row, uint kk, float v) {
    tb[row * BK + kk] = float16_t(v);
}
#include "gemm_stage_b.glsl"

void main() {
    const uint tid = gl_LocalInvocationID.x;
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
        return;
    }
    const uint nb = k / QK;
    for (uint i = tid; i < BM; i += WG_SIZE) {
        const uint r = m0 + i;
        rows_s[i] = r < rows ? (grouped != 0u ? grp[2u * grouped + grp[grouped + e] + r] : r) : 0xFFFFFFFFu;
    }
    barrier();

    const uint sg = gl_SubgroupID;
    const uint rm = (sg >> 2) * (BM / 2u), cn = (sg & 3u) * 32u;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc[FM][2];
    for (uint i = 0; i < FM; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            acc[i][j] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        }
    }

    for (uint k0 = 0; k0 < k; k0 += BK) {
        for (uint i = tid; i < BM * BK; i += WG_SIZE) {
            const uint row = i / BK, kk = i % BK;
            const uint s = rows_s[row];
            ta[i] = float16_t(s != 0xFFFFFFFFu ? a[(s / x_div) * k + k0 + kk] : 0.0);
        }
        stage_b(tid, n0, k0, ew, nb);
        barrier();
        for (uint kk = 0; kk < BK; kk += 16u) {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> fa[FM];
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> fb[2];
            for (uint i = 0; i < FM; ++i) {
                coopMatLoad(fa[i], ta, (rm + 16u * i) * BK + kk, BK, gl_CooperativeMatrixLayoutRowMajor);
            }
            for (uint j = 0; j < 2u; ++j) {
                coopMatLoad(fb[j], tb, (cn + 16u * j) * BK + kk, BK, gl_CooperativeMatrixLayoutColumnMajor);
            }
            for (uint i = 0; i < FM; ++i) {
                for (uint j = 0; j < 2u; ++j) {
                    acc[i][j] = coopMatMulAdd(fa[i], fb[j], acc[i][j]);
                }
            }
        }
        barrier();
    }

    for (uint i = 0; i < FM; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            coopMatStore(acc[i][j], tc, (rm + 16u * i) * BN + cn + 16u * j, BN, gl_CooperativeMatrixLayoutRowMajor);
        }
    }
    barrier();
    for (uint i = tid; i < BM * BN; i += WG_SIZE) {
        const uint row = i / BN, col = i % BN;
        const uint s = rows_s[row];
        const uint gn = n0 + col;
        if (s != 0xFFFFFFFFu && gn < n) {
            const uint ci = s * n + gn;
            c[ci] = accumulate != 0u ? c[ci] + tc[i] : tc[i];
        }
    }
}
