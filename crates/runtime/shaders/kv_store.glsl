// Write this chunk's K and V rows into the caches at their positions:
//   kc[pos[t] * width + i] = k[t * width + i]   (same for v)
// Positions come from a buffer so a decode command buffer stays reusable across steps.

#include "kv_type.glsl"

layout(constant_id = 0) const uint WG_SIZE = 256;
layout(local_size_x_id = 0) in;

layout(set = 0, binding = 0) readonly buffer K { float k[]; };
layout(set = 0, binding = 1) readonly buffer V { float v[]; };
layout(set = 0, binding = 2) writeonly buffer KC { KV_T kc[]; };
layout(set = 0, binding = 3) writeonly buffer VC { KV_T vc[]; };
layout(set = 0, binding = 4) readonly buffer P { uint pos[]; };
// Per-row KV base (cache row of position 0 of the row's sequence: seq × ctx).
layout(set = 0, binding = 5) readonly buffer Base { uint kvbase[]; };

layout(push_constant) uniform Push { uint width; };

void main() {
    const uint t = gl_WorkGroupID.y;
    const uint dst = (kvbase[t] + pos[t]) * width;
    for (uint i = gl_GlobalInvocationID.x; i < width; i += gl_NumWorkGroups.x * WG_SIZE) {
        kc[dst + i] = KV_ST(k[t * width + i]);
        vc[dst + i] = KV_ST(v[t * width + i]);
    }
}
