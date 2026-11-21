use naga::back::spv::{self, Options};
use naga::valid::{Capabilities, ValidationFlags, Validator};
use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let shader_path = PathBuf::from("shaders/vector_add.wgsl");
    println!("cargo:rerun-if-changed={}", shader_path.display());
    println!("cargo:rerun-if-changed=build.rs");

    let source = fs::read_to_string(&shader_path).expect("read vector_add.wgsl");
    let module = naga::front::wgsl::parse_str(&source).expect("parse WGSL");

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator
        .validate(&module)
        .expect("validate WGSL module");

    let spv_options = Options {
        lang_version: (1, 3),
        ..Options::default()
    };
    let words = spv::write_vec(&module, &info, &spv_options, None).expect("SPIR-V backend");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let rust_out = out_dir.join("shader_spv.rs");

    let mut body = String::from("pub static VECTOR_ADD_SPV: &[u32] = &[");
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            body.push_str(", ");
        }
        body.push_str(&format!("{w}"));
    }
    body.push_str("];");
    fs::write(&rust_out, body).expect("write shader_spv.rs");
}