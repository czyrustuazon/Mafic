// M1 smoke: storage buffer += 3.0 (source of truth for build-time SPIR-V).

@group(0) @binding(0)
var<storage, read_write> data: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= arrayLength(&data) {
        return;
    }
    data[i] += 3.0;
}