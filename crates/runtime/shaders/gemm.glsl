// M4: tiled GEMM for prefill: C[m, n] = dot(A[m, :], B[n, :]).
//
// A is M×K activations (f32), B is N×K weights (row-major, like GGUF/ggml; f32 or f16),
// C is M×N f32, accumulated in f32. Included by gemm_f32.comp / gemm_f16.comp (W_F16).
//
// Each workgroup computes a BM×BN tile of C, staging BK-wide slabs of A and B in shared
// memory; each thread owns a TM×TN micro-tile. All tile sizes are specialization constants,
// and the host requires WG_SIZE == (BM / TM) * (BN / TN). Any M, N, K (edges zero-padded).

layout(constant_id = 0) const uint WG_SIZE = 256;
layout(constant_id = 1) const uint BM = 64;
layout(constant_id = 2) const uint BN = 64;
layout(constant_id = 3) const uint BK = 16;
layout(constant_id = 4) const uint TM = 4;
layout(constant_id = 5) const uint TN = 4;
layout(local_size_x_id = 0) in;

layout(set = 0, binding = 0) readonly buffer A { float a[]; };

#if W_F16
// Two halves per uint; unpacked in-shader (no 16-bit storage feature needed).
layout(set = 0, binding = 1) readonly buffer B { uint b[]; };
float load_b(uint i) {
    const vec2 p = unpackHalf2x16(b[i >> 1]);
    return (i & 1u) != 0u ? p.y : p.x;
}
#else
layout(set = 0, binding = 1) readonly buffer B { float b[]; };
float load_b(uint i) { return b[i]; }
#endif

layout(set = 0, binding = 2) writeonly buffer C { float c[]; };

layout(push_constant) uniform Push { uint m; uint n; uint k; };

// K-major tiles: element (row, kk) at [kk * rows + row], so the inner loop reads TM / TN
// consecutive floats per k step.
shared float tile_a[BK * BM];
shared float tile_b[BK * BN];

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint tx = tid % (BN / TN);
    const uint ty = tid / (BN / TN);
    const uint m0 = gl_WorkGroupID.y * BM;
    const uint n0 = gl_WorkGroupID.x * BN;

    float acc[TM * TN];
    for (uint i = 0; i < TM * TN; ++i) {
        acc[i] = 0.0;
    }
    float ar[TM];
    float br[TN];

    for (uint k0 = 0; k0 < k; k0 += BK) {
        // Consecutive threads take consecutive k, so global loads run along rows.
        for (uint i = tid; i < BM * BK; i += WG_SIZE) {
            const uint row = i / BK, kk = i % BK;
            const uint gm = m0 + row, gk = k0 + kk;
            tile_a[kk * BM + row] = (gm < m && gk < k) ? a[gm * k + gk] : 0.0;
        }
        for (uint i = tid; i < BN * BK; i += WG_SIZE) {
            const uint row = i / BK, kk = i % BK;
            const uint gn = n0 + row, gk = k0 + kk;
            tile_b[kk * BN + row] = (gn < n && gk < k) ? load_b(gn * k + gk) : 0.0;
        }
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
        const uint gm = m0 + ty * TM + i;
        for (uint j = 0; j < TN; ++j) {
            const uint gn = n0 + tx * TN + j;
            if (gm < m && gn < n) {
                c[gm * n + gn] = acc[i * TN + j];
            }
        }
    }
}
