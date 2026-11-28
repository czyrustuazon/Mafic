//! Byte-level BPE tokenizer from GGUF vocab/merges (M8): `tokenizer.ggml.model = "gpt2"`
//! with the `qwen2` pre-tokenizer (Qwen2/Qwen3).
//!
//! Encoding: split out special tokens (CONTROL / USER_DEFINED) → pre-tokenize each span
//! with the qwen2 regex → map each piece's bytes through the GPT-2 byte↔unicode table →
//! apply merges lowest-rank-first → look up ids.
//!
//! The qwen2 regex (llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2`) uses `\s+(?!\S)`; the `regex`
//! crate has no lookahead, so a whitespace run followed by non-space gives its last char
//! back to the next piece, which is what the lookahead does.

use anyhow::{bail, Context, Result};
use regex::Regex;
use std::collections::HashMap;

use crate::{GgufFile, Value};

const QWEN2_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+";

const TOKEN_TYPE_CONTROL: i64 = 3;
const TOKEN_TYPE_USER_DEFINED: i64 = 4;

pub struct Tokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    /// (left id, right id) → (rank, merged id).
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Special token strings, longest first.
    specials: Vec<(String, u32)>,
    is_control: Vec<bool>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pre: Regex,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub add_bos: bool,
}

/// GPT-2 `bytes_to_unicode`: printable bytes map to themselves, the rest to U+0100.. .
fn byte_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let printable = |b: u32| (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
    let mut n = 0u32;
    for b in 0..256u32 {
        table[b as usize] = if printable(b) {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    table
}

fn int_of(v: &Value) -> Option<i64> {
    match *v {
        Value::I32(x) => Some(x as i64),
        Value::I64(x) => Some(x),
        Value::U32(x) => Some(x as i64),
        Value::I8(x) => Some(x as i64),
        Value::U8(x) => Some(x as i64),
        _ => None,
    }
}

impl Tokenizer {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let model = g.get("tokenizer.ggml.model").and_then(Value::as_str);
        if model != Some("gpt2") {
            bail!("tokenizer model {model:?} not supported (gpt2 byte-level BPE only)");
        }
        let pre = g.get("tokenizer.ggml.pre").and_then(Value::as_str).unwrap_or("default");
        if pre != "qwen2" {
            bail!("pre-tokenizer {pre:?} not supported yet (qwen2 only)");
        }
        let tokens: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .context("missing tokenizer.ggml.tokens")?
            .iter()
            .map(|v| v.as_str().map(str::to_owned).context("non-string token"))
            .collect::<Result<_>>()?;
        let types: Vec<i64> = g
            .get("tokenizer.ggml.token_type")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| int_of(v).unwrap_or(1)).collect())
            .unwrap_or_else(|| vec![1; tokens.len()]);
        let token_to_id: HashMap<String, u32> =
            tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();

        let mut merges = HashMap::new();
        for (rank, m) in g
            .get("tokenizer.ggml.merges")
            .and_then(Value::as_array)
            .context("missing tokenizer.ggml.merges")?
            .iter()
            .enumerate()
        {
            let s = m.as_str().context("non-string merge")?;
            let (a, b) = s.split_once(' ').with_context(|| format!("bad merge {s:?}"))?;
            let (Some(&ia), Some(&ib), Some(&im)) = (
                token_to_id.get(a),
                token_to_id.get(b),
                token_to_id.get(&format!("{a}{b}")),
            ) else {
                continue;
            };
            merges.entry((ia, ib)).or_insert((rank as u32, im));
        }

        let mut specials: Vec<(String, u32)> = types
            .iter()
            .enumerate()
            .filter(|(_, &t)| t == TOKEN_TYPE_CONTROL || t == TOKEN_TYPE_USER_DEFINED)
            .map(|(i, _)| (tokens[i].clone(), i as u32))
            .filter(|(s, _)| !s.is_empty())
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let is_control = types.iter().map(|&t| t == TOKEN_TYPE_CONTROL).collect();

        let byte_to_char = byte_table();
        let char_to_byte = byte_to_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let id = |k: &str| g.get(k).and_then(Value::as_u64).map(|v| v as u32);
        Ok(Self {
            tokens,
            token_to_id,
            merges,
            specials,
            is_control,
            byte_to_char,
            char_to_byte,
            pre: Regex::new(QWEN2_PATTERN)?,
            bos: id("tokenizer.ggml.bos_token_id"),
            eos: id("tokenizer.ggml.eos_token_id"),
            add_bos: g.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool).unwrap_or(false),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.token_to_id.get(s).copied()
    }

    /// Encode text. With `parse_special`, special-token strings in the text become their
    /// ids (like llama.cpp `parse_special = true`); otherwise they're tokenized as text.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if self.add_bos {
            out.extend(self.bos);
        }
        let mut rest = text;
        while !rest.is_empty() {
            let next = if parse_special {
                self.specials
                    .iter()
                    .filter_map(|(s, id)| rest.find(s.as_str()).map(|p| (p, s.len(), *id)))
                    // Earliest occurrence; longest special wins at equal positions.
                    .min_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)))
            } else {
                None
            };
            match next {
                Some((p, len, id)) => {
                    self.encode_text(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + len..];
                }
                None => {
                    self.encode_text(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    /// Pre-tokenized pieces of `text` (qwen2 rules).
    pub fn pre_tokenize<'t>(&self, text: &'t str) -> Vec<&'t str> {
        let mut pieces = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            let Some(m) = self.pre.find_at(text, pos) else { break };
            let mut end = m.end();
            let piece = &text[m.start()..end];
            // `\s+(?!\S)`: a pure-whitespace run (not ending in a newline) that is followed
            // by more text leaves its last char for the next piece.
            let all_ws = piece.chars().all(char::is_whitespace);
            let ends_nl = piece.ends_with('\n') || piece.ends_with('\r');
            if all_ws && !ends_nl && end < text.len() && piece.chars().count() > 1 {
                let last = piece.chars().last().unwrap();
                end -= last.len_utf8();
            }
            pieces.push(&text[m.start()..end]);
            pos = end;
        }
        pieces
    }

    fn encode_text(&self, text: &str, out: &mut Vec<u32>) {
        for piece in self.pre_tokenize(text) {
            let mapped: String = piece.bytes().map(|b| self.byte_to_char[b as usize]).collect();
            if let Some(&id) = self.token_to_id.get(&mapped) {
                out.push(id);
                continue;
            }
            let mut syms: Vec<u32> = mapped
                .chars()
                .map(|c| {
                    let mut buf = [0u8; 4];
                    self.token_to_id.get(c.encode_utf8(&mut buf) as &str).copied().unwrap_or(0)
                })
                .collect();
            loop {
                let mut best: Option<(u32, usize, u32)> = None; // (rank, index, merged)
                for i in 0..syms.len().saturating_sub(1) {
                    if let Some(&(rank, merged)) = self.merges.get(&(syms[i], syms[i + 1])) {
                        if best.map_or(true, |(r, _, _)| rank < r) {
                            best = Some((rank, i, merged));
                        }
                    }
                }
                let Some((_, i, merged)) = best else { break };
                syms[i] = merged;
                syms.remove(i + 1);
            }
            out.extend(syms);
        }
    }

    /// Raw bytes of one token (byte-level decoded). Control tokens decode to nothing unless
    /// `special` is set, in which case their text is returned.
    pub fn token_bytes(&self, id: u32, special: bool) -> Vec<u8> {
        let Some(s) = self.tokens.get(id as usize) else { return Vec::new() };
        if self.is_control.get(id as usize).copied().unwrap_or(false) {
            return if special { s.as_bytes().to_vec() } else { Vec::new() };
        }
        let mut out = Vec::with_capacity(s.len());
        for c in s.chars() {
            match self.char_to_byte.get(&c) {
                Some(&b) => out.push(b),
                None => {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32], special: bool) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.token_bytes(id, special)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// True for end-of-generation tokens (EOS, `<|endoftext|>`, `<|im_end|>`).
    pub fn is_eog(&self, id: u32) -> bool {
        Some(id) == self.eos
            || ["<|endoftext|>", "<|im_end|>"]
                .iter()
                .any(|s| self.token_to_id.get(*s) == Some(&id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_table_is_a_bijection() {
        let t = byte_table();
        let set: std::collections::HashSet<char> = t.iter().copied().collect();
        assert_eq!(set.len(), 256);
        assert_eq!(t[b'A' as usize], 'A');
        assert_eq!(t[b' ' as usize], 'Ġ'); // U+0120
        assert_eq!(t[b'\n' as usize], 'Ċ'); // U+010A
    }

    fn pieces(text: &str) -> Vec<String> {
        // Pre-tokenizer only; needs no vocab.
        let tk = Tokenizer {
            tokens: vec![],
            token_to_id: HashMap::new(),
            merges: HashMap::new(),
            specials: vec![],
            is_control: vec![],
            byte_to_char: byte_table(),
            char_to_byte: HashMap::new(),
            pre: Regex::new(QWEN2_PATTERN).unwrap(),
            bos: None,
            eos: None,
            add_bos: false,
        };
        tk.pre_tokenize(text).into_iter().map(str::to_owned).collect()
    }

    #[test]
    fn qwen2_pre_tokenizer_matches_lookahead_semantics() {
        assert_eq!(pieces("Hello world"), ["Hello", " world"]);
        assert_eq!(pieces("a   b"), ["a", "  ", " b"]);
        assert_eq!(pieces("x  5"), ["x", " ", " ", "5"]);
        assert_eq!(pieces("12345"), ["1", "2", "3", "4", "5"]);
        assert_eq!(pieces("don't stop"), ["don", "'t", " stop"]);
        assert_eq!(pieces("line\n\n  next"), ["line", "\n\n", " ", " next"]);
        assert_eq!(pieces("end   "), ["end", "   "]);
        assert_eq!(pieces("fn(x) {"), ["fn", "(x", ")", " {"]);
    }
}
