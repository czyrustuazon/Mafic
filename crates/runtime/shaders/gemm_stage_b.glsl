// Shared by gemm_q.glsl and gemm_qcm.glsl. The includer defines BN, BK, WG_SIZE, QTYPE, the
// push constant `n`, quant.glsl, and put_b(row, kk, value) for its tile layout.

// Stage the BN × BK weight slab [n0, n0+BN) × [k0, k0+BK) through put_b.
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
            put_b(row, part * 8u + b, v[b]);
        }
    }
#else
    for (uint i = tid; i < BN * BK; i += WG_SIZE) {
        const uint row = i / BK, kk = i % BK;
        const uint gn = n0 + row, gk = k0 + kk;
        put_b(row, kk, gn < n ? dq1((e * n + gn) * nb + gk / QK, gk % QK) : 0.0);
    }
#endif
}
