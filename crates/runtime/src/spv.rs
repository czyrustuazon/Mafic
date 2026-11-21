include!(concat!(env!("OUT_DIR"), "/shader_spv.rs"));

pub fn vector_add_spirv() -> &'static [u32] {
    VECTOR_ADD_SPV
}