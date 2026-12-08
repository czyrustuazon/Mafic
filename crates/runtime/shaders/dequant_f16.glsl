// M6: dequantize a whole weight matrix to packed f16 (two halves per uint), the B operand
// of gemm_f16 for prefill. Included by dequant_f16_{q4k,q6k}.comp. Grid-strided: each
// 32-lane group of threads decodes one 256-element block per iteration.

layout(constant_id = 0) const uint WG_SIZE = 256;
layout(local_size_x_id = 0) in;

layout(set = 0, binding = 0) readonly buffer W { uint wq[]; };
layout(set = 0, binding = 1) writeonly buffer Out { uint outh[]; };

layout(push_constant) uniform Push { uint blocks; };

#include "quant.glsl"
#include "f16_round.glsl"

void main() {
    const uint lane = gl_LocalInvocationID.x & 31u;
    const uint groups_total = gl_NumWorkGroups.x * (WG_SIZE / 32u);
    float v[8];
    for (uint block = gl_GlobalInvocationID.x / 32u; block < blocks; block += groups_total) {
        dq(block, lane, v);
        for (uint p = 0; p < 4u; ++p) {
            const uint idx = block * QK + dq_index(lane, 2u * p);
            outh[idx >> 1] = packHalf2x16(f16_rne(vec2(v[2u * p], v[2u * p + 1u])));
        }
    }
}
