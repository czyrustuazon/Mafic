// Round f32 to the nearest f16 value (ties to even), still held in an f32.
//
// Vulkan leaves the rounding of f32 → f16 conversions implementation-defined, and the AMD
// driver truncates (packHalf2x16 → v_cvt_pkrtz). Truncation is biased toward zero: on the
// 680M it put the f16 tensor-core GEMM ~1% off. Rounding first makes the value exactly
// representable, so the conversion that follows gives the same bits on every vendor.
#ifndef F16_ROUND_GLSL
#define F16_ROUND_GLSL

float f16_rne(float x) {
    const float ax = abs(x);
    if (ax < 6.103515625e-05) {
        // f16 subnormal range: multiples of 2^-24, the f32 ulp in [0.5, 1).
        precise float s = ax + 0.5;
        precise float t = s - 0.5;
        return x < 0.0 ? -t : t;
    }
    // Normal range: keep 10 mantissa bits, round the dropped 13 to nearest even.
    // A carry out of the mantissa bumps the exponent, which is the right result.
    const uint u = floatBitsToUint(x);
    return uintBitsToFloat((u + 0xFFFu + ((u >> 13) & 1u)) & 0xFFFFE000u);
}

vec2 f16_rne(vec2 v) { return vec2(f16_rne(v.x), f16_rne(v.y)); }

#endif
