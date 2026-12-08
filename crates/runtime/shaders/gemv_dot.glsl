// Int8 batched GEMV for MoE decode (included by gemv_dot_{q4k,q6k}.comp with QTYPE 12/14):
//
//   for each slot c of an expert's tile:   y[c, :] (+)= W[e] · x[c / x_div, :]
//
// x comes pre-quantized by quant_q8.comp (int8 per value + per-32-value (d, Σx)), so each
// (row, column) 32-value product is 8 packed 4×8-bit integer dot products. With XLO (spec
// constant 3, default on) the residual plane is added too, x ≈ d · (q + r / 254): 16 dot
// products per 32 values and ~15-bit x, so results track the f16 tensor-core path. With
// the q plane alone (llama.cpp's q8_1) the 30B's hidden state drifted 2–7% from the exact
// reference, vs ~3e-4 for the f16 path. Weights are
// unpacked once per item and reused for every column of the tile (NCOL slots routed to one
// expert, gemv_cols.glsl), which is what makes a second slot of the same expert cheap: the
// f32 GEMV (gemv_q_q4k.comp) re-unpacks weights and redoes 64 FMAs per value per column.
// x is read from global memory (L1/L2); no shared memory, so occupancy stays high.
//
// Bindings: W, XQ (packed int8 x), Y, Ids, XD ((d, Σx) per 32 values), Map. Push: n, k,
// x_div, use_ids, accumulate, use_map, cols, grouped, lo4 (uvec4 index of the residual
// plane). Spec: WG_SIZE, RPL (rows per lane; a subgroup covers rsg · RPL rows, rsg = rows
// side by side), NCOL (slots per tile), XLO.
//
// Work split as gemv_q_q4k.comp: one *item* = a run of values sharing weight bytes (Q4_K:
// 64 values, 32 qs bytes; Q6_K: 32 values), TPR = largest power of two ≤ 32 dividing the
// items per row, so with few items several rows sit side by side in a subgroup.

#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_integer_dot_product : require
#extension GL_GOOGLE_include_directive : require

layout(constant_id = 0) const uint WG_SIZE = 128;
layout(constant_id = 1) const uint RPL = 2; // rows per lane (a subgroup covers rsg · RPL rows)
layout(constant_id = 2) const uint NCOL = 8;
layout(constant_id = 3) const uint XLO = 1; // also use the residual plane of x
layout(local_size_x_id = 0) in;

#if QTYPE == 12
layout(set = 0, binding = 0) readonly buffer W { uvec4 w4[]; };
#elif QTYPE == 14
layout(set = 0, binding = 0) readonly buffer W { uint wq[]; };
#else
#error "gemv_dot: QTYPE 12 or 14"
#endif
layout(set = 0, binding = 1) readonly buffer XQ { uvec4 xq4[]; };
layout(set = 0, binding = 2) buffer Y { float y[]; };
layout(set = 0, binding = 3) readonly buffer Ids { uint ids[]; };
layout(set = 0, binding = 4) readonly buffer XD { vec2 xd[]; };
layout(set = 0, binding = 5) readonly buffer Map { uint emap[]; }; // emap.glsl

layout(push_constant) uniform Push {
    uint n;
    uint k;
    uint x_div;
    uint use_ids;
    uint accumulate;
    uint use_map;
    uint cols;
    uint grouped;
    uint lo4;
};

#include "emap.glsl"
#include "gemv_cols.glsl"

uint lowbit(uint v) {
    return v & (~v + 1u);
}

// Scale of the combined integer dot (254 · Σ w·q + Σ w·r with XLO).
const float XSCALE = XLO != 0u ? 1.0 / 254.0 : 1.0;

// Σ over 8 words of packed int8 products a · x, where x is 2 uvec4 at xq4[x4] (q plane),
// combined with the residual plane at xq4[lo4 + x4] when XLO.
int dot8(uint a0, uint a1, uint a2, uint a3, uint a4, uint a5, uint a6, uint a7, uint x4) {
    const uvec4 x0 = xq4[x4], x1 = xq4[x4 + 1u];
    int s = dotPacked4x8EXT(int(a0), int(x0.x)) + dotPacked4x8EXT(int(a1), int(x0.y)) + dotPacked4x8EXT(int(a2), int(x0.z)) + dotPacked4x8EXT(int(a3), int(x0.w))
          + dotPacked4x8EXT(int(a4), int(x1.x)) + dotPacked4x8EXT(int(a5), int(x1.y)) + dotPacked4x8EXT(int(a6), int(x1.z)) + dotPacked4x8EXT(int(a7), int(x1.w));
    if (XLO != 0u) {
        const uvec4 r0 = xq4[lo4 + x4], r1 = xq4[lo4 + x4 + 1u];
        const int r = dotPacked4x8EXT(int(a0), int(r0.x)) + dotPacked4x8EXT(int(a1), int(r0.y)) + dotPacked4x8EXT(int(a2), int(r0.z)) + dotPacked4x8EXT(int(a3), int(r0.w))
                    + dotPacked4x8EXT(int(a4), int(r1.x)) + dotPacked4x8EXT(int(a5), int(r1.y)) + dotPacked4x8EXT(int(a6), int(r1.z)) + dotPacked4x8EXT(int(a7), int(r1.w));
        s = s * 254 + r;
    }
    return s;
}

// The same over 4 words (one uvec4 of x).
int dot4(uint a0, uint a1, uint a2, uint a3, uint x4) {
    const uvec4 x0 = xq4[x4];
    int s = dotPacked4x8EXT(int(a0), int(x0.x)) + dotPacked4x8EXT(int(a1), int(x0.y)) + dotPacked4x8EXT(int(a2), int(x0.z)) + dotPacked4x8EXT(int(a3), int(x0.w));
    if (XLO != 0u) {
        const uvec4 r0 = xq4[lo4 + x4];
        s = s * 254 + dotPacked4x8EXT(int(a0), int(r0.x)) + dotPacked4x8EXT(int(a1), int(r0.y)) + dotPacked4x8EXT(int(a2), int(r0.z)) + dotPacked4x8EXT(int(a3), int(r0.w));
    }
    return s;
}

#if QTYPE == 12

const uint ITEMS_PER_BLOCK = 4u; // 64-value chunks

uint sbyte(uvec3 s, uint i) {
    return (s[i >> 2] >> ((i & 3u) << 3)) & 0xFFu;
}

// ggml get_scale_min_k4 for sub-block `j` (0..7) from the 12 scale bytes.
void scale_min(uvec3 s, uint j, out float sc, out float mn) {
    if (j < 4u) {
        sc = float(sbyte(s, j) & 63u);
        mn = float(sbyte(s, j + 4u) & 63u);
    } else {
        sc = float((sbyte(s, j + 4u) & 0xFu) | ((sbyte(s, j - 4u) >> 6) << 4));
        mn = float((sbyte(s, j + 4u) >> 4) | ((sbyte(s, j) >> 6) << 4));
    }
}

#else // Q6_K

const uint ITEMS_PER_BLOCK = 8u; // 32-value groups

uint q_byte(uint off) {
    return (wq[off >> 2] >> ((off & 3u) << 3)) & 0xFFu;
}

// 8 little-endian words starting at byte `off` (2-byte aligned: Q6_K blocks are 210 B).
void load8(uint off, out uint v[8]) {
    const uint w0 = off >> 2;
    if ((off & 3u) == 0u) {
        for (uint i = 0; i < 8u; ++i) {
            v[i] = wq[w0 + i];
        }
    } else {
        uint prev = wq[w0];
        for (uint i = 0; i < 8u; ++i) {
            const uint next = wq[w0 + i + 1u];
            v[i] = (prev >> 16) | (next << 16);
            prev = next;
        }
    }
}

#endif

void main() {
    const uint nb = k / 256u;
    const uint items = nb * ITEMS_PER_BLOCK;
    const uint tpr = min(32u, lowbit(items));
    const uint rsg = 32u / tpr; // rows side by side per subgroup
    const uint lane = gl_SubgroupInvocationID;
    const uint sub = lane / tpr;
    const uint t = lane % tpr;
    uint expert = 0u;
    uint colv[NCOL];
    uint nc = 0u;
    if (!gemv_columns(expert, colv, nc)) {
        return; // no columns, or the other residency pass owns them (uniform)
    }
    const uint row_base = (gl_WorkGroupID.x * (WG_SIZE / 32u) + gl_SubgroupID) * rsg * RPL;
    const uint xrow4 = k / 16u; // uvec4s per quantized x row
    const uint xrowd = k / 32u; // (d, s) pairs per x row

    float acc[RPL * NCOL];
    for (uint i = 0; i < RPL * NCOL; ++i) {
        acc[i] = 0.0;
    }
    for (uint it = t; it < items; it += tpr) {
        const uint b = it / ITEMS_PER_BLOCK, jq = it % ITEMS_PER_BLOCK;
        for (uint i = 0; i < RPL; ++i) {
            const uint row = row_base + sub + rsg * i;
            if (row >= n) {
                continue;
            }
#if QTYPE == 12
            // Chunk jq: 32 qs bytes; low nibbles = sub-block 2jq, high = 2jq+1.
            const uint blk = ((expert * n + row) * nb + b) * 9u;
            const uvec4 hd = w4[blk];
            const uvec4 qa = w4[blk + 1u + 2u * jq];
            const uvec4 qb = w4[blk + 2u + 2u * jq];
            const vec2 dm = unpackHalf2x16(hd.x);
            float sc0, mn0, sc1, mn1;
            scale_min(hd.yzw, 2u * jq, sc0, mn0);
            scale_min(hd.yzw, 2u * jq + 1u, sc1, mn1);
            const uvec4 la = qa & 0x0F0F0F0Fu, lb = qb & 0x0F0F0F0Fu;
            const uvec4 ha = (qa >> 4) & 0x0F0F0F0Fu, hb = (qb >> 4) & 0x0F0F0F0Fu;
            const float dlo = dm.x * sc0 * XSCALE, dhi = dm.x * sc1 * XSCALE;
            const float mlo = dm.y * mn0, mhi = dm.y * mn1;
            for (uint j = 0; j < NCOL; ++j) {
                if (j < nc) {
                    const uint xr = colv[j] / x_div;
                    const uint x4 = xr * xrow4 + b * 16u + jq * 4u;
                    const uint xs = xr * xrowd + b * 8u + 2u * jq;
                    const vec2 ds0 = xd[xs], ds1 = xd[xs + 1u];
                    const int ilo = dot8(la.x, la.y, la.z, la.w, lb.x, lb.y, lb.z, lb.w, x4);
                    const int ihi = dot8(ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w, x4 + 2u);
                    acc[i * NCOL + j] += dlo * ds0.x * float(ilo) + dhi * ds1.x * float(ihi) - mlo * ds0.y - mhi * ds1.y;
                }
            }
#else
            // Group jq of block b: half h = jq / 4, g = jq % 4; values 128h + 32g + l.
            const uint h = jq >> 2, g = jq & 3u;
            const uint bb = ((expert * n + row) * nb + b) * 210u;
            uint ql[8], qh[8];
            load8(bb + 64u * h + 32u * (g & 1u), ql);
            load8(bb + 128u + 32u * h, qh);
            const float d = unpackHalf2x16(q_byte(bb + 208u) | (q_byte(bb + 209u) << 8)).x;
            const uint sidx = bb + 192u + 8u * h + 2u * g;
            const float sa = d * float(bitfieldExtract(int(q_byte(sidx)), 0, 8));
            const float sb = d * float(bitfieldExtract(int(q_byte(sidx + 1u)), 0, 8));
            const uint nsh = 4u * (g >> 1), hsh = 2u * g;
            uint wv[8];
            for (uint w = 0; w < 8u; ++w) {
                // 6-bit q in 0..63 per byte; q - 32 as int8: flip bit 5, then sign-extend it.
                const uint q = ((ql[w] >> nsh) & 0x0F0F0F0Fu) | (((qh[w] >> hsh) & 0x03030303u) << 4);
                const uint f = q ^ 0x20202020u;
                const uint sgn = f & 0x20202020u;
                wv[w] = f | (sgn << 1) | (sgn << 2);
            }
            for (uint j = 0; j < NCOL; ++j) {
                if (j < nc) {
                    const uint xr = colv[j] / x_div;
                    const uint x4 = xr * xrow4 + b * 16u + h * 8u + g * 2u;
                    const float dx = xd[xr * xrowd + b * 8u + 4u * h + g].x * XSCALE;
                    const int ia = dot4(wv[0], wv[1], wv[2], wv[3], x4);
                    const int ib = dot4(wv[4], wv[5], wv[6], wv[7], x4 + 1u);
                    acc[i * NCOL + j] += dx * (sa * float(ia) + sb * float(ib));
                }
            }
#endif
        }
    }
    // Reduce each row over its tpr lanes (uniform loops: every lane participates).
    for (uint i = 0; i < RPL; ++i) {
        for (uint j = 0; j < NCOL; ++j) {
            float s = acc[i * NCOL + j];
            for (uint off = tpr >> 1; off > 0u; off >>= 1) {
                s += subgroupShuffleXor(s, off);
            }
            const uint row = row_base + sub + rsg * i;
            if (t == 0u && row < n && j < nc) {
                const uint yi = colv[j] * n + row;
                y[yi] = accumulate != 0u ? y[yi] + s : s;
            }
        }
    }
}
