// VOP3 result and source modifiers on float instructions, one per lane, for
// tools/native_rdna2/check_float_forms.py. Same record layout, kernel body and
// host interface as float.hip: S0 is f, S1 is c and S2 is the low word of b.
// The destination starts as 0, or as S2 for the forms that accumulate into it.
// Only the instruction text differs from float.hip.
#include <hip/hip_runtime.h>
#include <cstdint>

struct In { uint64_t a, b; uint32_t c, f; };

#define SET "s_setreg_b32 hwreg(HW_REG_MODE, 0, 10), %[m]\n s_nop 7\n"
#define K(name, start, body) extern "C" __global__ void k_##name(const In* in, uint64_t* out, uint32_t mode) { \
    int i = blockIdx.x * 64 + threadIdx.x; In x = in[i]; uint32_t s2 = (uint32_t)x.b, r = start; body; out[i] = r; }
// A and B are the source operands as written, "%1" and "%2" with any neg or abs.
#define UNARY(name, op, mods) K(name, 0, { asm volatile(SET #op " %0, %1 " mods : "+v"(r) : "v"(x.f), [m]"s"(mode)); })
#define BINARY(name, op, A, B, mods) K(name, 0, { asm volatile(SET #op " %0, " A ", " B " " mods \
    : "+v"(r) : "v"(x.f), "v"(x.c), [m]"s"(mode)); })
#define ACCUMULATE(name, op, A, B, mods) K(name, s2, { asm volatile(SET #op " %0, " A ", " B " " mods \
    : "+v"(r) : "v"(x.f), "v"(x.c), [m]"s"(mode)); })
#define TERNARY(name, op, mods) K(name, 0, { asm volatile(SET #op " %0, %1, %2, %3 " mods \
    : "+v"(r) : "v"(x.f), "v"(x.c), "v"(s2), [m]"s"(mode)); })

// CLAMP and each OMOD, alone and with CLAMP. The assembler wants clamp first.
#define RESULT(M, name, op, ...) \
    M(name##_clamp, op, __VA_ARGS__ "clamp") M(name##_mul2, op, __VA_ARGS__ "mul:2") \
    M(name##_mul4, op, __VA_ARGS__ "mul:4") M(name##_div2, op, __VA_ARGS__ "div:2") \
    M(name##_clamp_mul2, op, __VA_ARGS__ "clamp mul:2") M(name##_clamp_mul4, op, __VA_ARGS__ "clamp mul:4") \
    M(name##_clamp_div2, op, __VA_ARGS__ "clamp div:2")

RESULT(BINARY, v_add_f32, v_add_f32_e64, "%1", "%2",)
RESULT(BINARY, v_sub_f32, v_sub_f32_e64, "%1", "%2",)
RESULT(BINARY, v_mul_f32, v_mul_f32_e64, "%1", "%2",)
RESULT(BINARY, v_mul_legacy_f32, v_mul_legacy_f32_e64, "%1", "%2",)
// v_fmac_f32 is VOP2 with a VOP3 form, v_fmac_f32_e64; v_fma_f32 is VOP3 only.
RESULT(ACCUMULATE, v_fmac_f32, v_fmac_f32_e64, "%1", "%2",)
RESULT(TERNARY, v_fma_f32, v_fma_f32,)
BINARY(v_min_f32_clamp, v_min_f32_e64, "%1", "%2", "clamp")
BINARY(v_max_f32_clamp, v_max_f32_e64, "%1", "%2", "clamp")
BINARY(v_min_f32_mul2, v_min_f32_e64, "%1", "%2", "mul:2")
BINARY(v_max_f32_div2, v_max_f32_e64, "%1", "%2", "div:2")
UNARY(v_fract_f32, v_fract_f32_e32, "")
UNARY(v_fract_f32_mul2, v_fract_f32_e64, "mul:2")
UNARY(v_fract_f32_div2, v_fract_f32_e64, "div:2")
// The byte conversions check_float_forms_gpu.py runs with OMOD and CLAMP.
UNARY(v_cvt_f32_ubyte0_mul2, v_cvt_f32_ubyte0_e64, "mul:2")
UNARY(v_cvt_f32_ubyte2_div2, v_cvt_f32_ubyte2_e64, "div:2")
UNARY(v_cvt_f32_ubyte3_clamp, v_cvt_f32_ubyte3_e64, "clamp")
// Source modifiers where check_float_forms_gpu.py leaves the sign of a legacy zero open.
BINARY(v_mul_legacy_f32_neg1, v_mul_legacy_f32_e64, "-%1", "%2", "")
BINARY(v_mul_legacy_f32_neg2, v_mul_legacy_f32_e64, "%1", "-%2", "")
BINARY(v_mul_legacy_f32_neg3, v_mul_legacy_f32_e64, "-%1", "-%2", "")
BINARY(v_mul_legacy_f32_abs1, v_mul_legacy_f32_e64, "|%1|", "%2", "")
BINARY(v_mul_legacy_f32_abs3, v_mul_legacy_f32_e64, "|%1|", "|%2|", "")
BINARY(v_mul_legacy_f32_neg2_clamp, v_mul_legacy_f32_e64, "%1", "-%2", "clamp")
BINARY(v_mul_legacy_f32_abs1_clamp, v_mul_legacy_f32_e64, "|%1|", "%2", "clamp")
ACCUMULATE(v_fmac_f32_neg1_clamp, v_fmac_f32_e64, "-%1", "%2", "clamp")
ACCUMULATE(v_fmac_f32_abs2_clamp, v_fmac_f32_e64, "%1", "|%2|", "clamp")
// VOP3P CLAMP. S0 of v_fma_mix_f32 is an f16 in the low half, as in float.hip.
TERNARY(v_fma_mix_f32_clamp, v_fma_mix_f32, "op_sel_hi:[1,0,0] clamp")
TERNARY(v_fma_mixlo_f16_clamp, v_fma_mixlo_f16, "clamp")
TERNARY(v_fma_mixhi_f16_clamp, v_fma_mixhi_f16, "clamp")
