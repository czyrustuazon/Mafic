// M4: matrix-vector product for decode (M = 1): y[n] = dot(W[n, :], x).
//
// W is row-major N×K (one row per output feature, like GGUF/ggml weights); x and y are
// f32; accumulation is f32. Included by gemv_f32.comp / gemv_f16.comp, which set W_F16.
//
// One 32-lane subgroup owns ROWS consecutive rows and strides over K four elements at a
// time, so each x load is reused across ROWS rows. The host requires K % 4 == 0.
// Tunables are specialization constants: WG_SIZE (multiple of 32) and ROWS.

#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(constant_id = 0) const uint WG_SIZE = 128;
layout(constant_id = 1) const uint ROWS = 1;
layout(local_size_x_id = 0) in;

const uint SUBGROUP = 32;

#if W_F16
// Four halves per uvec2; unpacking in-shader avoids needing shaderFloat16/16-bit storage.
layout(set = 0, binding = 0) readonly buffer W { uvec2 w[]; };
vec4 load_w(uint i) {
    const uvec2 p = w[i];
    return vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
}
#else
layout(set = 0, binding = 0) readonly buffer W { vec4 w[]; };
vec4 load_w(uint i) { return w[i]; }
#endif

layout(set = 0, binding = 1) readonly buffer X { vec4 x[]; };
layout(set = 0, binding = 2) writeonly buffer Y { float y[]; };

layout(push_constant) uniform Push { uint n; uint k; };

void main() {
    const uint k4 = k / 4;
    const uint row0 = (gl_WorkGroupID.x * (WG_SIZE / SUBGROUP) + gl_SubgroupID) * ROWS;

    float acc[ROWS];
    for (uint r = 0; r < ROWS; ++r) {
        acc[r] = 0.0;
    }

    for (uint i = gl_SubgroupInvocationID; i < k4; i += SUBGROUP) {
        const vec4 xv = x[i];
        for (uint r = 0; r < ROWS; ++r) {
            const uint row = row0 + r;
            if (row < n) {
                acc[r] += dot(load_w(row * k4 + i), xv);
            }
        }
    }

    for (uint r = 0; r < ROWS; ++r) {
        const float s = subgroupAdd(acc[r]);
        if (subgroupElect() && row0 + r < n) {
            y[row0 + r] = s;
        }
    }
}
