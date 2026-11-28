// GEMV input modes (push constant `xmode`), shared by the quantized GEMV kernels:
//   XIN_PLAIN    x as given
//   XIN_RMSNORM  x ∘ g (g = norm weight, binding 4); the kernel scales each output by
//                1/sqrt(mean(x²) + eps) at the end (RMS norm fused into its consumer)
//   XIN_SWIGLU   x is a fused gate|up row of 2k floats: silu(gate) · up (SwiGLU fused
//                into the down projection)
const uint XIN_PLAIN = 0;
const uint XIN_RMSNORM = 1;
const uint XIN_SWIGLU = 2;
