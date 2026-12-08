// Shared block decoding for quantized weights (ggml layouts). The includer declares
//   readonly buffer ... { uint wq[]; };
// and defines QTYPE: 0 = F32, 12 = Q4_K, 14 = Q6_K (ggml type ids).
//
// Every type is processed in 256-element "blocks" by one 32-lane subgroup: lane `lane`
// decodes 8 values, `dq(block, lane, v)` fills them and `dq_index(lane, i)` says where
// value i sits inside the block. Pairs (v[2p], v[2p+1]) are always adjacent elements.
//
// Q4_K block (144 B): half d, half dmin, u8 scales[12] (6-bit scale/min pairs), u8 qs[128].
// Q6_K block (210 B): u8 ql[128], u8 qh[64], i8 scales[16], half d. Not 4-byte aligned,
// so Q6_K is read bytewise out of the u32 array.

const uint QK = 256;

#if QTYPE == 0
const uint BLOCK_BYTES = 1024;
#elif QTYPE == 12
const uint BLOCK_BYTES = 144;
#elif QTYPE == 14
const uint BLOCK_BYTES = 210;
#else
#error "unsupported QTYPE"
#endif

uint q_byte(uint off) {
    return (wq[off >> 2] >> ((off & 3u) << 3)) & 0xFFu;
}

#if QTYPE == 0

uint dq_index(uint lane, uint i) { return lane * 8u + i; }

void dq(uint block, uint lane, out float v[8]) {
    const uint base = block * 256u + lane * 8u;
    for (uint i = 0; i < 8u; ++i) {
        v[i] = uintBitsToFloat(wq[base + i]);
    }
}

#elif QTYPE == 12

// Lane → (j = 64-value chunk, h = low/high nibble, l0 = 8-value offset in the chunk).
uint dq_index(uint lane, uint i) {
    const uint j = lane >> 3, h = (lane >> 2) & 1u, l0 = (lane & 3u) * 8u;
    return 64u * j + 32u * h + l0 + i;
}

uint q4k_scale_byte(uint base, uint i) {
    return (wq[base + 1u + (i >> 2)] >> ((i & 3u) << 3)) & 0xFFu;
}

// ggml get_scale_min_k4.
void q4k_scale_min(uint base, uint j, out uint sc, out uint mn) {
    if (j < 4u) {
        sc = q4k_scale_byte(base, j) & 63u;
        mn = q4k_scale_byte(base, j + 4u) & 63u;
    } else {
        sc = (q4k_scale_byte(base, j + 4u) & 0xFu) | ((q4k_scale_byte(base, j - 4u) >> 6) << 4);
        mn = (q4k_scale_byte(base, j + 4u) >> 4) | ((q4k_scale_byte(base, j) >> 6) << 4);
    }
}

void dq(uint block, uint lane, out float v[8]) {
    const uint base = block * 36u; // 144 B = 36 words
    const vec2 dm = unpackHalf2x16(wq[base]);
    const uint j = lane >> 3, h = (lane >> 2) & 1u, l0 = (lane & 3u) * 8u;
    uint sc, mn;
    q4k_scale_min(base, 2u * j + h, sc, mn);
    const float d = dm.x * float(sc);
    const float m = dm.y * float(mn);
    const uint w = base + 4u + (32u * j + l0) / 4u;
    const uint w0 = wq[w], w1 = wq[w + 1u];
    const uint shift = 4u * h;
    for (uint i = 0; i < 4u; ++i) {
        v[i] = d * float((w0 >> (8u * i + shift)) & 0xFu) - m;
        v[i + 4u] = d * float((w1 >> (8u * i + shift)) & 0xFu) - m;
    }
}

#elif QTYPE == 14

// Lane → (n = 128-value half, u): handles l = 2u, 2u+1 and the four 32-strided groups g.
// Value i: l = 2u + (i & 1), g = i >> 1, element 128n + l + 32g.
uint dq_index(uint lane, uint i) {
    const uint n = lane >> 4, u = lane & 15u;
    return 128u * n + 2u * u + (i & 1u) + 32u * (i >> 1);
}

int q6k_scale(uint b, uint idx) {
    return bitfieldExtract(int(q_byte(b + 192u + idx)), 0, 8);
}

void dq(uint block, uint lane, out float v[8]) {
    // `precise`: without it the AMD compiler rewrites this decode differently in the NCOL = 1
    // and NCOL > 1 gemv_q pipelines (results a few ulps apart), and batched decode must match
    // decode alone bit for bit.
    precise float pv[8];
    const uint b = block * 210u;
    const float d = unpackHalf2x16(q_byte(b + 208u) | (q_byte(b + 209u) << 8)).x;
    const uint n = lane >> 4, u = lane & 15u;
    const uint is = u >> 3; // l / 16 for l in {2u, 2u+1}
    precise const float s0 = d * float(q6k_scale(b, 8u * n + is + 0u));
    precise const float s1 = d * float(q6k_scale(b, 8u * n + is + 2u));
    precise const float s2 = d * float(q6k_scale(b, 8u * n + is + 4u));
    precise const float s3 = d * float(q6k_scale(b, 8u * n + is + 6u));
    for (uint li = 0; li < 2u; ++li) {
        const uint l = 2u * u + li;
        const uint qa = q_byte(b + 64u * n + l);
        const uint qb = q_byte(b + 64u * n + l + 32u);
        const uint qh = q_byte(b + 128u + 32u * n + l);
        pv[li + 0u] = s0 * float(int((qa & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32);
        pv[li + 2u] = s1 * float(int((qb & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32);
        pv[li + 4u] = s2 * float(int((qa >> 4) | (((qh >> 4) & 3u) << 4)) - 32);
        pv[li + 6u] = s3 * float(int((qb >> 4) | (((qh >> 6) & 3u) << 4)) - 32);
    }
    v = pv;
}

#endif

// ---- Single-value dequant (GEMM tile staging: each value is reused across a whole tile
// of activation rows, so per-element decoding is cheap enough). dq1(block, i) = element i
// (0..255) of `block`.
#if QTYPE == 0

float dq1(uint block, uint i) {
    return uintBitsToFloat(wq[block * 256u + i]);
}

#elif QTYPE == 12

float dq1(uint block, uint i) {
    const uint base = block * 36u;
    const vec2 dm = unpackHalf2x16(wq[base]);
    const uint j = i >> 6, l = i & 63u; // 64-value chunk, offset in it
    uint sc, mn;
    q4k_scale_min(base, 2u * j + (l >> 5), sc, mn);
    const uint qi = 32u * j + (l & 31u);
    const uint byte = (wq[base + 4u + (qi >> 2)] >> ((qi & 3u) << 3)) & 0xFFu;
    const uint q = (l < 32u) ? (byte & 0xFu) : (byte >> 4);
    return dm.x * float(sc) * float(q) - dm.y * float(mn);
}

#elif QTYPE == 14

float dq1(uint block, uint i) {
    const uint b = block * 210u;
    const float d = unpackHalf2x16(q_byte(b + 208u) | (q_byte(b + 209u) << 8)).x;
    const uint n = i >> 7, r = i & 127u, g = r >> 5, l = r & 31u;
    const uint qlb = q_byte(b + 64u * n + l + 32u * (g & 1u));
    const uint lo = (g < 2u) ? (qlb & 0xFu) : (qlb >> 4);
    const uint hi = (q_byte(b + 128u + 32u * n + l) >> (2u * g)) & 3u;
    return d * float(q6k_scale(b, 8u * n + (l >> 4) + 2u * g)) * float(int(lo | (hi << 4)) - 32);
}

#endif
