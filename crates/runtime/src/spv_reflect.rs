//! Minimal SPIR-V reflection for portability checks (M16).
//!
//! Two questions a pipeline must answer before it reaches a driver that differs from the
//! one it was developed on:
//!
//! - **Shared memory.** How many bytes of `Workgroup` storage does the shader declare for
//!   a given set of specialization constants? Array lengths may be spec constants or
//!   `OpSpecConstantOp` expressions (`shared float xs[NCOL * XCHUNK]`), so they are
//!   evaluated with the pipeline's actual values. The 4090 allows 48 KiB, RDNA3 64 KiB,
//!   the Radeon 680M 32 KiB; a pipeline over the limit fails (or misbehaves) only on the
//!   smaller devices.
//! - **Subgroup use.** Does the shader use subgroup operations or built-ins? AMD drivers
//!   default to wave64, so such a pipeline must pin `requiredSubgroupSize`.
//!
//! The size model is natural packing (scalars by width, vectors by count with vec3 padded
//! to vec4, arrays by length, structs as the sum of 16-byte-aligned members), each
//! variable rounded up to 16 bytes. It matches what NVIDIA's driver reports for our
//! shaders and errs high, never low.

use anyhow::{bail, Context, Result};
use std::collections::HashMap;

const MAGIC: u32 = 0x0723_0203;

// Opcodes.
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_MATRIX: u32 = 24;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT_TRUE: u32 = 41;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_CONSTANT: u32 = 43;
const OP_SPEC_CONSTANT_TRUE: u32 = 48;
const OP_SPEC_CONSTANT_FALSE: u32 = 49;
const OP_SPEC_CONSTANT: u32 = 50;
const OP_SPEC_CONSTANT_OP: u32 = 52;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;

const DECORATION_SPEC_ID: u32 = 1;
const DECORATION_BUILTIN: u32 = 11;
const STORAGE_WORKGROUP: u32 = 4;

/// GroupNonUniform* (61..=68) and CooperativeMatrixKHR.
fn is_subgroup_capability(c: u32) -> bool {
    (61..=68).contains(&c) || c == 6022
}

/// SubgroupSize, NumSubgroups, SubgroupId, SubgroupLocalInvocationId, and the subgroup
/// mask built-ins.
fn is_subgroup_builtin(b: u32) -> bool {
    matches!(b, 36 | 38 | 40 | 41 | 4416..=4420)
}

#[derive(Clone, Debug)]
enum Type {
    Scalar(u64),
    Vector(u32, u32),
    Matrix(u32, u32),
    Array(u32, u32),
    Struct(Vec<u32>),
}

#[derive(Clone, Debug)]
enum Const {
    Value(u64),
    /// Spec constant: (SpecId, default).
    Spec(Option<u32>, u64),
    /// `OpSpecConstantOp` (opcode, operand ids).
    Op(u32, Vec<u32>),
}

/// What [`reflect`] found in one SPIR-V module.
#[derive(Debug, Clone)]
pub struct Reflection {
    types: HashMap<u32, Type>,
    consts: HashMap<u32, Const>,
    spec_ids: HashMap<u32, u32>,
    /// Pointee type of every `Workgroup` variable.
    workgroup_vars: Vec<u32>,
    pub uses_subgroups: bool,
}

/// Parse `words` (one SPIR-V module).
pub fn reflect(words: &[u32]) -> Result<Reflection> {
    if words.len() < 5 || words[0] != MAGIC {
        bail!("not a SPIR-V module");
    }
    let mut r = Reflection {
        types: HashMap::new(),
        consts: HashMap::new(),
        spec_ids: HashMap::new(),
        workgroup_vars: Vec::new(),
        uses_subgroups: false,
    };
    let mut pointers: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if count == 0 || i + count > words.len() {
            bail!("malformed SPIR-V at word {i}");
        }
        let a = &words[i + 1..i + count];
        match op {
            OP_CAPABILITY if is_subgroup_capability(a[0]) => r.uses_subgroups = true,
            OP_DECORATE if a.len() >= 3 && a[1] == DECORATION_SPEC_ID => {
                r.spec_ids.insert(a[0], a[2]);
            }
            OP_DECORATE if a.len() >= 3 && a[1] == DECORATION_BUILTIN && is_subgroup_builtin(a[2]) => {
                r.uses_subgroups = true;
            }
            OP_TYPE_BOOL => {
                r.types.insert(a[0], Type::Scalar(4));
            }
            OP_TYPE_INT | OP_TYPE_FLOAT => {
                r.types.insert(a[0], Type::Scalar(u64::from(a[1]) / 8));
            }
            OP_TYPE_VECTOR => {
                r.types.insert(a[0], Type::Vector(a[1], a[2]));
            }
            OP_TYPE_MATRIX => {
                r.types.insert(a[0], Type::Matrix(a[1], a[2]));
            }
            OP_TYPE_ARRAY => {
                r.types.insert(a[0], Type::Array(a[1], a[2]));
            }
            OP_TYPE_STRUCT => {
                r.types.insert(a[0], Type::Struct(a[1..].to_vec()));
            }
            OP_TYPE_POINTER => {
                pointers.insert(a[0], (a[1], a[2]));
            }
            OP_CONSTANT => {
                r.consts.insert(a[1], Const::Value(literal(&a[2..])));
            }
            OP_CONSTANT_TRUE => {
                r.consts.insert(a[1], Const::Value(1));
            }
            OP_CONSTANT_FALSE => {
                r.consts.insert(a[1], Const::Value(0));
            }
            OP_SPEC_CONSTANT => {
                r.consts.insert(a[1], Const::Spec(None, literal(&a[2..])));
            }
            OP_SPEC_CONSTANT_TRUE => {
                r.consts.insert(a[1], Const::Spec(None, 1));
            }
            OP_SPEC_CONSTANT_FALSE => {
                r.consts.insert(a[1], Const::Spec(None, 0));
            }
            OP_SPEC_CONSTANT_OP => {
                r.consts.insert(a[1], Const::Op(a[2], a[3..].to_vec()));
            }
            OP_VARIABLE if a[2] == STORAGE_WORKGROUP => {
                let &(_, pointee) = pointers.get(&a[0]).context("Workgroup variable without a pointer type")?;
                r.workgroup_vars.push(pointee);
            }
            _ => {}
        }
        i += count;
    }
    // Attach SpecIds (decorations come before the constants they decorate).
    for (id, c) in r.consts.iter_mut() {
        if let Const::Spec(sid, _) = c {
            *sid = r.spec_ids.get(id).copied();
        }
    }
    Ok(r)
}

fn literal(w: &[u32]) -> u64 {
    match w {
        [lo] => u64::from(*lo),
        [lo, hi, ..] => u64::from(*lo) | (u64::from(*hi) << 32),
        [] => 0,
    }
}

impl Reflection {
    /// Bytes of `Workgroup` storage with specialization constants `spec` (`(SpecId,
    /// value)`; unspecified ones take their defaults).
    pub fn workgroup_bytes(&self, spec: &[(u32, u32)]) -> Result<u64> {
        let spec: HashMap<u32, u64> = spec.iter().map(|&(id, v)| (id, u64::from(v))).collect();
        let mut total = 0;
        for &t in &self.workgroup_vars {
            total += self.size_of(t, &spec, 0)?.next_multiple_of(16);
        }
        Ok(total)
    }

    fn size_of(&self, id: u32, spec: &HashMap<u32, u64>, depth: u32) -> Result<u64> {
        if depth > 32 {
            bail!("type nesting too deep");
        }
        Ok(match self.types.get(&id).with_context(|| format!("unknown type %{id}"))? {
            Type::Scalar(b) => *b,
            Type::Vector(e, n) => {
                let n = if *n == 3 { 4 } else { *n };
                u64::from(n) * self.size_of(*e, spec, depth + 1)?
            }
            Type::Matrix(c, n) => u64::from(*n) * self.size_of(*c, spec, depth + 1)?,
            Type::Array(e, len) => self.eval(*len, spec, 0)? * self.size_of(*e, spec, depth + 1)?,
            Type::Struct(members) => {
                let mut s = 0;
                for &m in members {
                    s += self.size_of(m, spec, depth + 1)?.next_multiple_of(16);
                }
                s
            }
        })
    }

    fn eval(&self, id: u32, spec: &HashMap<u32, u64>, depth: u32) -> Result<u64> {
        if depth > 64 {
            bail!("spec constant expression too deep");
        }
        let v = |o: u32| self.eval(o, spec, depth + 1);
        Ok(match self.consts.get(&id).with_context(|| format!("array length %{id} is not a constant"))? {
            Const::Value(x) => *x,
            Const::Spec(sid, default) => sid.and_then(|s| spec.get(&s).copied()).unwrap_or(*default),
            Const::Op(op, o) => {
                let (x, y) = (v(o[0])?, o.get(1).map(|&b| v(b)).transpose()?.unwrap_or(0));
                match op {
                    128 => x.wrapping_add(y),       // IAdd
                    130 => x.wrapping_sub(y),       // ISub
                    132 => x.wrapping_mul(y),       // IMul
                    134 | 135 => x.checked_div(y).context("division by zero in spec constant")?, // UDiv, SDiv
                    137 | 139 => x.checked_rem(y).context("modulo by zero in spec constant")?,   // UMod, SMod
                    194 | 195 => x >> y,            // ShiftRightLogical / Arithmetic
                    196 => x << y,                  // ShiftLeftLogical
                    197 => x | y,                   // BitwiseOr
                    198 => x ^ y,                   // BitwiseXor
                    199 => x & y,                   // BitwiseAnd
                    113 | 114 => x,                 // UConvert, SConvert
                    169 => {
                        // Select(cond, a, b)
                        if x != 0 { y } else { v(o[2])? }
                    }
                    other => bail!("unsupported OpSpecConstantOp opcode {other}"),
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spv::shader;

    fn bytes(name: &str, spec: &[(u32, u32)]) -> u64 {
        let s = shader(name).unwrap_or_else(|| panic!("{name} not embedded"));
        reflect(s.words).unwrap().workgroup_bytes(spec).unwrap()
    }

    #[test]
    fn known_shared_sizes() {
        // gemm_qcm: ta 32×36 + tb 128×36 f16vec2, tcs 8×256 floats, rows_s 32 uints.
        assert_eq!(bytes("gemm_qcm_q4k", &[]), 4608 + 18432 + 8192 + 128);
        // gemv_q: xs[NCOL × XCHUNK] floats + red[NCOL × 32], spec NCOL (2), XCHUNK (3).
        assert_eq!(bytes("gemv_q_q6k", &[(2, 1)]), 2048 * 4 + 128);
        assert_eq!(bytes("gemv_q_q6k", &[(2, 4)]), 4 * 2048 * 4 + 512);
        assert_eq!(bytes("gemv_q_q6k", &[(2, 4), (3, 1024)]), 4 * 1024 * 4 + 512);
        assert_eq!(bytes("gemv_q_q4k", &[(2, 4), (3, 1024)]), 4 * 1024 * 4 + 512);
        // attn_prefill: qs 16×32 + ks BKV×33 + vs BKV×32 vec4, ss 16×BKV, rowpos 16, maxpos.
        let attn = |bkv: u64| 16 * 32 * 16 + bkv * 33 * 16 + bkv * 32 * 16 + 16 * bkv * 4 + 64 + 16;
        assert_eq!(bytes("attn_prefill", &[]), attn(32));
        assert_eq!(bytes("attn_prefill_f16", &[(0, 16)]), attn(16));
    }

    #[test]
    fn subgroup_use_detected() {
        let uses = |n: &str| reflect(shader(n).unwrap().words).unwrap().uses_subgroups;
        assert!(uses("gemm_qcm_q4k"));
        assert!(uses("gemv_q_q6k"));
        assert!(!uses("attn_prefill"));
        assert!(!uses("add"));
    }
}
