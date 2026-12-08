// KV cache element type. Included by the KV shaders' shared bodies; the `*_f16.comp`
// wrappers define KV_F16 (f16 storage, f32 math; needs storageBuffer16BitAccess).
#ifdef KV_F16
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define KV_T float16_t
#define KV_T4 f16vec4
#include "f16_round.glsl"
#define KV_ST(x) float16_t(f16_rne(x))
#else
#define KV_T float
#define KV_T4 vec4
#define KV_ST(x) (x)
#endif
