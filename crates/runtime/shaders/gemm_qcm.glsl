// Prefill GEMM on tensor cores (VK_KHR_cooperative_matrix, f16 × f16 → f32, 16×16×16).
// Same interface and semantics as gemm_q.glsl (dense or MoE-grouped via the tile list;
// optional accumulate). Included by gemm_qcm_{f32,q4k,q6k}.comp and gemm_qcm_g_*.comp.
//
// Workgroup = 8 subgroups computing a BM × BN = 32 × 128 tile of C; subgroup s owns the
// 16 × 32 block (s / 4, s % 4) as FM × 2 accumulator matrices; accumulation stays f32.
// (64-row tiles were ~2× slower with the register prefetch below: 17 vs 66–77 TFLOP/s on
// the 4090, presumably register spills.)
//
// Pipeline per BK = 64 slab (4 k-steps):
//   1. store the slab's packed f16 values (registers) into shared memory; barrier
//   2. issue the next slab's global loads (raw: f32 activations, quantized weights)
//   3. MMAs on the shared slab
//   4. convert the raw next slab to packed f16 in registers (the ALU work overlaps the
//      tensor cores: it doesn't depend on the MMAs); barrier
// Shared tiles hold f16 pairs (f16vec2: half the store instructions) with rows padded to
// BKP = 72 values, so rows start on different banks.
//
// Weights per slab: Q4_K: one 32-byte qs chunk per row (low nibbles → first 32 values, high
// → last 32), two threads per row, one uvec4 each. Q6_K: 32 values per thread from 16-byte
// runs of ql / qh (blocks are 210 bytes, so runs are read as 5 words + shift), loaded once
// per two slabs (see the Q6_K section).
//
// Keep the coopmat ops out of branches: making the MMAs (or the epilogue) conditional on a
// subgroup-uniform flag (skipping the all-padding row half of a partly filled MoE tile),
// even one from subgroupAny(), took every shape, dense ones included, to ~16 TFLOP/s.
//
// The result leaves through a 16 × 16 staging area per subgroup (rows can be scattered by
// the grouping, and accumulate reads C).

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require

const uint WG_SIZE = 256;
// Split-K variant (dense only): the epilogue writes partials to `part`. A specialization
// constant, not a runtime test of `ksplit`: on the 4090 even an untaken runtime branch to a
// second output buffer in the epilogue takes every shape to ~16 TFLOP/s, so the variant is
// its own pipeline and the plain GEMM's code is unchanged.
layout(constant_id = 0) const bool SPLITK = false;
#ifndef CM_BM
#define CM_BM 32
#endif
const uint BM = CM_BM;
const uint FM = CM_BM / 32; // 16-row fragments per subgroup
const uint BN = 128;
const uint BK = 64;
const uint BKP = BK + 8u;   // padded row stride (values) of the shared tiles
const uint BKP2 = BKP / 2u; // in f16 pairs
layout(local_size_x = 256) in;

layout(set = 0, binding = 0) readonly buffer W { uint wq[]; };
layout(set = 0, binding = 0) readonly buffer W4 { uvec4 w4[]; }; // same buffer, 16-byte view
layout(set = 0, binding = 1) readonly buffer A { vec4 a4[]; };
layout(set = 0, binding = 2) buffer C { float c[]; };
layout(set = 0, binding = 3) readonly buffer G { uint grp[]; };
layout(set = 0, binding = 4) readonly buffer Map { uint emap[]; }; // emap.glsl
// Split-K partials [ksplit][m][n] (dense only), summed into C by splitk_reduce.comp.
layout(set = 0, binding = 5) writeonly buffer Part { float part[]; };

layout(push_constant) uniform Push {
    uint m;          // dense: rows; grouped: total slots S
    uint n;
    uint k;
    uint x_div;
    uint grouped;    // 0 dense, else number of experts E
    uint accumulate; // C += instead of C =
    uint use_map;    // emap.glsl pass (grouped only)
    // Dense split-K: workgroup z covers K values [z·k/ksplit, (z+1)·k/ksplit) (whole 256-value
    // blocks) and writes its partial to `part`; 1 = no split. Small-M GEMMs (batched decode,
    // m = 8–16) have only n / 128 workgroups without it: 4 for a 512-wide projection.
    uint ksplit;
};

// This workgroup's K range (whole range unless split). Computed from the workgroup id and
// push constants each time, never stored in a global: with the loop bounds in (private)
// globals the driver no longer treats the MMA loop as uniform and every shape drops to
// ~16 TFLOP/s on the 4090 (as with branches around the MMAs, below).
uint k_beg() {
    return gl_WorkGroupID.z * (k / ksplit);
}
uint k_end() {
    return (gl_WorkGroupID.z + 1u) * (k / ksplit);
}

#include "quant.glsl"
#include "emap.glsl"
#include "f16_round.glsl"

shared f16vec2 ta[BM * BKP2]; // A tile, row-major: values (m, kk) at pair m * BKP2 + kk / 2
shared f16vec2 tb[BN * BKP2]; // B tile, (n, kk) at pair n * BKP2 + kk / 2 (column-major K × N)
shared float tcs[8 * 256];    // per-subgroup 16 × 16 output staging
shared uint rows_s[BM];

// --- A: BM × BK floats per slab, A_V4 vec4 per thread ---
const uint A_V4 = BM * BK / 4u / WG_SIZE;
vec4 ra[A_V4];         // raw (next slab)
f16vec2 pa[2u * A_V4]; // packed (slab to store)

void load_a(uint tid, uint k0) {
    for (uint r = 0; r < A_V4; ++r) {
        const uint i = tid + WG_SIZE * r;
        const uint row = i / (BK / 4u), c4 = i % (BK / 4u);
        const uint s = rows_s[row];
        ra[r] = s != 0xFFFFFFFFu ? a4[((s / x_div) * k + k0) / 4u + c4] : vec4(0.0);
    }
}

void convert_a() {
    for (uint r = 0; r < A_V4; ++r) {
        pa[2u * r] = f16vec2(f16_rne(ra[r].xy));
        pa[2u * r + 1u] = f16vec2(f16_rne(ra[r].zw));
    }
}

void store_a(uint tid) {
    for (uint r = 0; r < A_V4; ++r) {
        const uint i = tid + WG_SIZE * r;
        const uint row = i / (BK / 4u), c4 = i % (BK / 4u);
        const uint o = row * BKP2 + c4 * 2u;
        ta[o] = pa[2u * r];
        ta[o + 1u] = pa[2u * r + 1u];
    }
}

// --- B: BN × BK weights per slab; thread → (row tid / 2, part tid % 2), 32 values: kk in
// [16 part, 16 part + 16) and [32 + 16 part, 32 + 16 part + 16) ---
f16vec2 pb[16]; // packed: pairs 0..7 → first run, 8..15 → second run

void store_b(uint tid) {
    const uint row = tid >> 1, part = tid & 1u;
    const uint o = row * BKP2 + 8u * part;
    for (uint i = 0; i < 8u; ++i) {
        tb[o + i] = pb[i];
        tb[o + 16u + i] = pb[8u + i];
    }
}

#if QTYPE == 12
uvec4 rb_q; // 16 bytes of the row's 32-byte qs chunk
uvec4 rb_h; // block header: d, dmin | 12 scale bytes
bool rb_ok;

void load_b(uint tid, uint n0, uint k0, uint e, uint nb) {
    const uint row = tid >> 1, part = tid & 1u;
    const uint gn = n0 + row;
    rb_ok = gn < n;
    if (rb_ok) {
        const uint blk = (e * n + gn) * nb + k0 / QK;
        const uint j = (k0 % QK) / 64u; // qs chunk
        rb_h = w4[blk * 9u];
        rb_q = w4[blk * 9u + 1u + 2u * j + part];
    }
}

uint sbyte(uvec3 s, uint i) {
    return (s[i >> 2] >> ((i & 3u) << 3)) & 0xFFu;
}

void scale_min_h(uvec3 s, uint j, out float sc, out float mn) {
    if (j < 4u) {
        sc = float(sbyte(s, j) & 63u);
        mn = float(sbyte(s, j + 4u) & 63u);
    } else {
        sc = float((sbyte(s, j + 4u) & 0xFu) | ((sbyte(s, j - 4u) >> 6) << 4));
        mn = float((sbyte(s, j + 4u) >> 4) | ((sbyte(s, j) >> 6) << 4));
    }
}

// Byte b of the chunk → kk = b (low nibble, sub-block 2j), 32 + b (high, 2j + 1).
void convert_b(uint k0, uint n0, uint e, uint nb) {
    if (!rb_ok) {
        for (uint i = 0; i < 16u; ++i) {
            pb[i] = f16vec2(0.0);
        }
        return;
    }
    const uint j = (k0 % QK) / 64u;
    const vec2 dm = unpackHalf2x16(rb_h.x);
    float sc0, mn0, sc1, mn1;
    scale_min_h(rb_h.yzw, 2u * j, sc0, mn0);
    scale_min_h(rb_h.yzw, 2u * j + 1u, sc1, mn1);
    const float d0 = dm.x * sc0, m0 = dm.y * mn0, d1 = dm.x * sc1, m1 = dm.y * mn1;
    for (uint w = 0; w < 4u; ++w) {
        const uint q = rb_q[w];
        for (uint b = 0; b < 4u; b += 2u) {
            const uint q0 = q >> (8u * b), q1 = q >> (8u * b + 8u);
            pb[2u * w + b / 2u] = f16vec2(f16_rne(vec2(d0 * float(q0 & 0xFu) - m0, d0 * float(q1 & 0xFu) - m0)));
            pb[8u + 2u * w + b / 2u] = f16vec2(f16_rne(vec2(d1 * float((q0 >> 4) & 0xFu) - m1, d1 * float((q1 >> 4) & 0xFu) - m1)));
        }
    }
}
#elif QTYPE == 14
// Staging works per 128-value half (two slabs, gp = 0 and 1), whose slabs use the same ql /
// qh bytes (low vs high nibbles, qh bits 0–3 vs 4–7): the raw half is loaded once, both
// slabs are converted together when gp = 0 is due (gp = 1 waits packed in pb2), and the next
// half's loads go out when gp = 1 is due, two slabs ahead of their use (4090, m = 2048,
// 8B ffn_down: 55 TFLOP/s with all of it loaded per slab, 62 loading once per half, 64
// two slabs ahead; 76 with no weight loads at all, Q4_K 80).
//
// Tried and slower: staging the raw half cooperatively (a warp loads one row's ql / qh /
// scales as consecutive words, realigns with a shuffle, stores to a 16 KB shared buffer;
// threads read their runs from there): 36 TFLOP/s, correct, and not explained by occupancy,
// bank conflicts, the shuffle or load latency (each ruled out separately); its binary was
// 49 KB against 30 KB here.
uvec4 rb_l0, rb_l1, rb_hq; // 16 bytes each: ql run (groups 0/2), ql run (1/3), qh run
uvec2 rb_sc;               // the half's 8 scale bytes
float rb_d;
bool rb_ok;
f16vec2 pb2[16];           // the gp = 1 slab, packed

// 8 bytes starting at an even byte `off`.
uvec2 load8(uint off) {
    const uint w = off >> 2, sh = (off & 3u) * 8u;
    const uint x0 = wq[w], x1 = wq[w + 1u];
    if (sh == 0u) {
        return uvec2(x0, x1);
    }
    const uint x2 = wq[w + 2u];
    return uvec2((x0 >> sh) | (x1 << (32u - sh)), (x1 >> sh) | (x2 << (32u - sh)));
}

// 16 bytes starting at byte `off` (any alignment).
uvec4 load16(uint off) {
    const uint w = off >> 2, sh = (off & 3u) * 8u;
    const uint x0 = wq[w], x1 = wq[w + 1u], x2 = wq[w + 2u], x3 = wq[w + 3u];
    if (sh == 0u) {
        return uvec4(x0, x1, x2, x3);
    }
    const uint x4 = wq[w + 4u];
    return uvec4((x0 >> sh) | (x1 << (32u - sh)), (x1 >> sh) | (x2 << (32u - sh)),
                 (x2 >> sh) | (x3 << (32u - sh)), (x3 >> sh) | (x4 << (32u - sh)));
}

// Called with the slab about to be prefetched (kn): loads the raw half that is due next.
void load_b(uint tid, uint n0, uint kn, uint e, uint nb) {
    const uint row = tid >> 1, part = tid & 1u;
    const uint gn = n0 + row;
    rb_ok = gn < n;
    const bool gp1 = ((kn / 64u) & 1u) != 0u;
    const uint kt = gp1 ? kn + BK : kn; // first slab of the half to load
    if (rb_ok && (gp1 ? kt < k_end() : kn == k_beg())) {
        const uint b0 = ((e * n + gn) * nb + kt / QK) * 210u;
        const uint h = (kt % QK) / 128u;
        // Values 128h + 32g + l, g ∈ 0..3, l ∈ [16 part, 16 part + 16).
        rb_l0 = load16(b0 + 64u * h + 16u * part);
        rb_l1 = load16(b0 + 64u * h + 32u + 16u * part);
        rb_hq = load16(b0 + 128u + 32u * h + 16u * part);
        rb_sc = load8(b0 + 192u + 8u * h);
        const uint dw = b0 + 208u;
        rb_d = unpackHalf2x16(wq[dw >> 2] >> ((dw & 2u) * 8u)).x;
    }
}

float q6_scale(uint i) { // signed scale byte i of the half
    return float(bitfieldExtract(int(rb_sc[i >> 2]), int((i & 3u) * 8u), 8));
}

// Group 2gp → kk = l, group 2gp+1 → kk = 32 + l.
float q6v(uvec4 l, uvec4 hq, uint w, uint b, uint nsh, uint hsh, float s) {
    const uint sh = 8u * b;
    const uint lo = (l[w] >> (sh + nsh)) & 0xFu;
    const uint hi = (hq[w] >> (sh + hsh)) & 3u;
    return s * float(int(lo | (hi << 4)) - 32);
}

void convert_b(uint kn, uint n0, uint e, uint nb) {
    if (((kn / 64u) & 1u) != 0u) {
        pb = pb2;
        return;
    }
    if (!rb_ok) {
        for (uint i = 0; i < 16u; ++i) {
            pb[i] = f16vec2(0.0);
            pb2[i] = f16vec2(0.0);
        }
        return;
    }
    const uint part = gl_LocalInvocationID.x & 1u;
    const float s0 = rb_d * q6_scale(part), s1 = rb_d * q6_scale(part + 2u);
    const float s2 = rb_d * q6_scale(part + 4u), s3 = rb_d * q6_scale(part + 6u);
    for (uint w = 0; w < 4u; ++w) {
        for (uint b = 0; b < 4u; b += 2u) {
            const uint i = 2u * w + b / 2u;
            pb[i] = f16vec2(f16_rne(vec2(q6v(rb_l0, rb_hq, w, b, 0u, 0u, s0), q6v(rb_l0, rb_hq, w, b + 1u, 0u, 0u, s0))));
            pb[8u + i] = f16vec2(f16_rne(vec2(q6v(rb_l1, rb_hq, w, b, 0u, 2u, s1), q6v(rb_l1, rb_hq, w, b + 1u, 0u, 2u, s1))));
            pb2[i] = f16vec2(f16_rne(vec2(q6v(rb_l0, rb_hq, w, b, 4u, 4u, s2), q6v(rb_l0, rb_hq, w, b + 1u, 4u, 4u, s2))));
            pb2[8u + i] = f16vec2(f16_rne(vec2(q6v(rb_l1, rb_hq, w, b, 4u, 6u, s3), q6v(rb_l1, rb_hq, w, b + 1u, 4u, 6u, s3))));
        }
    }
}
#else
// Generic (f32 weights): dequantized at convert time (no raw prefetch).
void load_b(uint tid, uint n0, uint k0, uint e, uint nb) {
}

void convert_b(uint k0, uint n0, uint e, uint nb) {
    const uint tid = gl_LocalInvocationID.x;
    const uint row = tid >> 1, part = tid & 1u;
    const uint gn = n0 + row;
    for (uint i = 0; i < 16u; ++i) {
        const uint kk = (i < 8u ? 16u * part : 32u + 16u * part) + 2u * (i % 8u);
        const uint gk = k0 + kk;
        pb[i] = gn < n ? f16vec2(f16_rne(vec2(dq1((e * n + gn) * nb + gk / QK, gk % QK), dq1((e * n + gn) * nb + (gk + 1u) / QK, (gk + 1u) % QK)))) : f16vec2(0.0);
    }
}
#endif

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

    const uint kb = k_beg(), ke = k_end();
    load_a(tid, kb);
    load_b(tid, n0, kb, ew, nb);
    convert_a();
    convert_b(kb, n0, ew, nb);
    for (uint k0 = kb; k0 < ke; k0 += BK) {
        store_a(tid);
        store_b(tid);
        barrier();
        const bool more = k0 + BK < ke;
        if (more) {
            load_a(tid, k0 + BK);
            load_b(tid, n0, k0 + BK, ew, nb);
        }
        for (uint kk = 0; kk < BK; kk += 16u) {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> fa[FM];
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> fb[2];
            for (uint i = 0; i < FM; ++i) {
                coopMatLoad(fa[i], ta, (rm + 16u * i) * BKP2 + kk / 2u, BKP2, gl_CooperativeMatrixLayoutRowMajor);
            }
            for (uint j = 0; j < 2u; ++j) {
                coopMatLoad(fb[j], tb, (cn + 16u * j) * BKP2 + kk / 2u, BKP2, gl_CooperativeMatrixLayoutColumnMajor);
            }
            for (uint i = 0; i < FM; ++i) {
                for (uint j = 0; j < 2u; ++j) {
                    acc[i][j] = coopMatMulAdd(fa[i], fb[j], acc[i][j]);
                }
            }
        }
        if (more) {
            convert_a();
            convert_b(k0 + BK, n0, ew, nb);
        }
        barrier();
    }

    // Each subgroup writes its fragments through its own 16 × 16 staging area.
    const uint lane = gl_SubgroupInvocationID;
    for (uint i = 0; i < FM; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            coopMatStore(acc[i][j], tcs, sg * 256u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            for (uint q = lane; q < 256u; q += 32u) {
                const uint s = rows_s[rm + 16u * i + q / 16u];
                const uint gn = n0 + cn + 16u * j + q % 16u;
                if (s != 0xFFFFFFFFu && gn < n) {
                    const uint ci = s * n + gn;
                    if (SPLITK) {
                        part[gl_WorkGroupID.z * m * n + ci] = tcs[sg * 256u + q];
                    } else {
                        c[ci] = accumulate != 0u ? c[ci] + tcs[sg * 256u + q] : tcs[sg * 256u + q];
                    }
                }
            }
            subgroupBarrier();
        }
    }
}
