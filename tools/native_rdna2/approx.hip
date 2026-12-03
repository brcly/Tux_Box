// The approximate float instructions, one per lane, for
// tools/native_rdna2/check_approx.py. Same record layout, kernel body and host
// interface as float.hip: S0 is f and S1 is c. The destination starts as 0 for
// the f32 forms and as the low word of b for the f16 forms, so the result shows
// which destination bits an f16 instruction keeps. Only the instruction text
// differs from float.hip.
#include <hip/hip_runtime.h>
#include <cstdint>

struct In { uint64_t a, b; uint32_t c, f; };

#define SET "s_setreg_b32 hwreg(HW_REG_MODE, 0, 10), %[m]\n s_nop 7\n"
#define K(op, start, body) extern "C" __global__ void k_##op(const In* in, uint64_t* out, uint32_t mode) { \
    int i = blockIdx.x * 64 + threadIdx.x; In x = in[i]; uint32_t s2 = (uint32_t)x.b, r = start; body; out[i] = r; }
#define UNARY(op) K(op, 0, { asm volatile(SET #op " %0, %1" : "+v"(r) : "v"(x.f), [m]"s"(mode)); })
#define HALF(op) K(op, s2, { asm volatile(SET #op " %0, %1" : "+v"(r) : "v"(x.f), [m]"s"(mode)); })
#define BINARY(op) K(op, 0, { asm volatile(SET #op " %0, %1, %2" : "+v"(r) : "v"(x.f), "v"(x.c), [m]"s"(mode)); })

UNARY(v_rcp_f32)
UNARY(v_rcp_iflag_f32)
UNARY(v_rsq_f32)
UNARY(v_sqrt_f32)
UNARY(v_log_f32)
UNARY(v_exp_f32)
UNARY(v_sin_f32)
UNARY(v_cos_f32)
BINARY(v_ldexp_f32)
HALF(v_rcp_f16)
HALF(v_rsq_f16)
HALF(v_sqrt_f16)
HALF(v_log_f16)
HALF(v_exp_f16)
HALF(v_sin_f16)
HALF(v_cos_f16)
// gfx1030 refuses v_rcp_legacy_f32, v_rsq_legacy_f32, v_log_legacy_f32,
// v_exp_legacy_f32, v_rcp_clamp_f32 and v_rsq_clamp_f32.
