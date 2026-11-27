//! Shader build:
//! - `shaders/vector_add.wgsl` → SPIR-V via naga (M1 smoke only).
//! - `shaders/*.comp` (GLSL) → SPIR-V via `glslc` from the Vulkan SDK (M3+ kernels). Each
//!   shader is embedded with its sha256 (`spv_hash`, keyed into the autotune DB).

use naga::back::spv::{self, Options};
use naga::valid::{Capabilities, ValidationFlags, Validator};
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mut body = String::new();

    body.push_str(&words_static("VECTOR_ADD_SPV", &compile_wgsl("shaders/vector_add.wgsl")));

    let glslc = find_glslc();
    let mut entries = Vec::new();
    let mut sources: Vec<PathBuf> = fs::read_dir("shaders")
        .expect("read shaders/")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "comp"))
        .collect();
    sources.sort();

    for src in &sources {
        let stem = src.file_stem().unwrap().to_str().unwrap().to_owned();
        let spv_path = out_dir.join(format!("{stem}.spv"));
        let output = Command::new(&glslc)
            .args(["--target-env=vulkan1.3", "-O", "-fshader-stage=compute"])
            .arg(src)
            .arg("-o")
            .arg(&spv_path)
            .output()
            .unwrap_or_else(|e| panic!("run {}: {e}", glslc.display()));
        if !output.status.success() {
            panic!(
                "glslc failed for {}:\n{}",
                src.display(),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let bytes = fs::read(&spv_path).expect("read compiled SPIR-V");
        assert!(bytes.len() % 4 == 0, "SPIR-V size not a multiple of 4");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let hash = hex(&Sha256::digest(&bytes));
        let ident = format!("GLSL_{}", stem.to_uppercase());
        body.push_str(&words_static(&format!("{ident}_SPV"), &words));
        entries.push(format!(
            "    EmbeddedShader {{ name: {stem:?}, words: {ident}_SPV, spv_hash: {hash:?} }},\n"
        ));
    }

    body.push_str("pub static GLSL_SHADERS: &[EmbeddedShader] = &[\n");
    for e in entries {
        body.push_str(&e);
    }
    body.push_str("];\n");

    fs::write(out_dir.join("shader_spv.rs"), body).expect("write shader_spv.rs");
}

fn find_glslc() -> PathBuf {
    let exe = if cfg!(windows) { "glslc.exe" } else { "glslc" };
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        for bin in ["Bin", "bin"] {
            let p = Path::new(&sdk).join(bin).join(exe);
            if p.exists() {
                return p;
            }
        }
    }
    // Fall back to PATH.
    if Command::new(exe).arg("--version").output().is_ok() {
        return PathBuf::from(exe);
    }
    panic!(
        "glslc not found. Install the LunarG Vulkan SDK and set VULKAN_SDK \
         (e.g. C:\\VulkanSDK\\1.4.363.0), or put glslc on PATH."
    );
}

fn compile_wgsl(path: &str) -> Vec<u32> {
    let source = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let module = naga::front::wgsl::parse_str(&source).expect("parse WGSL");
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .expect("validate WGSL module");
    let options = Options {
        lang_version: (1, 3),
        ..Options::default()
    };
    spv::write_vec(&module, &info, &options, None).expect("SPIR-V backend")
}

fn words_static(name: &str, words: &[u32]) -> String {
    let list: Vec<String> = words.iter().map(|w| w.to_string()).collect();
    format!("pub static {name}: &[u32] = &[{}];\n", list.join(", "))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
