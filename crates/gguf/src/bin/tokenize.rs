//! Print token ids for a text (to compare with llama.cpp `llama-tokenize --ids`).
//!
//! Usage: `vulkan-llm-tokenize <model.gguf> <text> [--no-special]`
//! Text escapes `\n` and `\t` are expanded.

use anyhow::{Context, Result};
use vulkan_llm_gguf::tokenizer::Tokenizer;
use vulkan_llm_gguf::GgufFile;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().context("usage: vulkan-llm-tokenize <model.gguf> <text> [--no-special]")?;
    let text = args.next().context("missing text")?.replace("\\n", "\n").replace("\\t", "\t");
    let special = !args.any(|a| a == "--no-special");
    let tok = Tokenizer::from_gguf(&GgufFile::open(&path)?)?;
    let ids = tok.encode(&text, special);
    println!("{ids:?}");
    assert_eq!(tok.decode(&ids, true), text, "decode(encode(text)) != text");
    Ok(())
}
