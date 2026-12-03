// Float arithmetic instructions, one per lane, for tools/native_rdna2/check_float.py.
// Same record layout and host interface as kernels.hip: S0 is f, S1 is c and
// S2 is the low word of b. The destination starts as 0, or as S2 for the forms
// that accumulate into it.
#include <hip/hip_runtime.h>
#include <cstdint>

struct In { uint64_t a, b; uint32_t c, f; };

#define SET "s_setreg_b32 hwreg(HW_REG_MODE, 0, 10), %[m]\n s_nop 7\n"
#define K(op, start, body) extern "C" __global__ void k_##op(const In* in, uint64_t* out, uint32_t mode) { \
    int i = blockIdx.x * 64 + threadIdx.x; In x = in[i]; uint32_t s2 = (uint32_t)x.b, r = start; body; out[i] = r; }
#define UNARY(op) K(op, 0, { asm volatile(SET #op " %0, %1" : "+v"(r) : "v"(x.f), [m]"s"(mode)); })
#define BINARY(op) K(op, 0, { asm volatile(SET #op " %0, %1, %2" : "+v"(r) : "v"(x.f), "v"(x.c), [m]"s"(mode)); })
#define ACCUMULATE(op) K(op, s2, { asm volatile(SET #op " %0, %1, %2" : "+v"(r) : "v"(x.f), "v"(x.c), [m]"s"(mode)); })
#define TERNARY(op, mods) K(op, 0, { asm volatile(SET #op " %0, %1, %2, %3" mods \
    : "+v"(r) : "v"(x.f), "v"(x.c), "v"(s2), [m]"s"(mode)); })

BINARY(v_add_f32)
BINARY(v_sub_f32)
BINARY(v_subrev_f32)
BINARY(v_mul_f32)
BINARY(v_min_f32)
BINARY(v_max_f32)
ACCUMULATE(v_fmac_f32)
TERNARY(v_fma_f32, "")
K(v_fmamk_f32, 0, { asm volatile(SET "v_fmamk_f32 %0, %1, 0x3f800001, %2"
    : "+v"(r) : "v"(x.f), "v"(x.c), [m]"s"(mode)); })
K(v_fmaak_f32, 0, { asm volatile(SET "v_fmaak_f32 %0, %1, %2, 0x3f800001"
    : "+v"(r) : "v"(x.f), "v"(x.c), [m]"s"(mode)); })
UNARY(v_rndne_f32)
UNARY(v_trunc_f32)
UNARY(v_floor_f32)
UNARY(v_ceil_f32)
UNARY(v_cvt_f32_i32)
UNARY(v_cvt_f32_u32)
UNARY(v_cvt_i32_f32)
UNARY(v_cvt_u32_f32)
// S0 is an f16 in the low half; S1 and S2 are f32, as the Vulkan driver emits it.
TERNARY(v_fma_mix_f32, " op_sel_hi:[1,0,0]")
TERNARY(v_fma_mixlo_f16, "")
ACCUMULATE(v_pk_fmac_f16)
// The DX9 multiply forms gfx1030 assembles. It refuses v_mac_f32, v_mad_f32,
// v_madak_f32, v_madmk_f32, v_mac_legacy_f32 and v_mad_legacy_f32.
BINARY(v_mul_legacy_f32)
ACCUMULATE(v_fmac_legacy_f32)
TERNARY(v_fma_legacy_f32, "")
K(legacy_fmac_e64, s2, { asm volatile(SET "v_fmac_legacy_f32_e64 %0, %1, %2"
    : "+v"(r) : "v"(x.f), "v"(x.c), [m]"s"(mode)); })
K(legacy_fmac_clamp, s2, { asm volatile(SET "v_fmac_legacy_f32_e64 %0, -%1, |%2| clamp"
    : "+v"(r) : "v"(x.f), "v"(x.c), [m]"s"(mode)); })
K(legacy_fma_div2, 0, { asm volatile(SET "v_fma_legacy_f32 %0, |%1|, -%2, %3 div:2"
    : "+v"(r) : "v"(x.f), "v"(x.c), "v"(s2), [m]"s"(mode)); })

// Nonzero destination sentinels expose changes to the unselected half.
#define MIX_PROBE(name, op, mods) K(name, 0xa55a5aa5, { asm volatile(SET #op " %0, %1, %2, %3 " mods \
    : "+v"(r) : "v"(x.f), "v"(x.c), "v"(s2), [m]"s"(mode)); })
MIX_PROBE(mixlo_keep, v_fma_mixlo_f16, "")
MIX_PROBE(mixhi_keep, v_fma_mixhi_f16, "")
MIX_PROBE(mixlo_selected, v_fma_mixlo_f16, "op_sel:[1,0,0] op_sel_hi:[1,1,0] clamp")
MIX_PROBE(mixhi_selected, v_fma_mixhi_f16, "op_sel:[0,1,1] op_sel_hi:[0,1,1]")
MIX_PROBE(packed_fma, v_pk_fma_f16, "")
MIX_PROBE(packed_selected, v_pk_fma_f16, "op_sel:[1,0,1] op_sel_hi:[0,1,0] neg_lo:[1,0,1] neg_hi:[0,1,0] clamp")

// Exercise FP16_OVFL separately from the ten rounding, denormal and NaN bits.
#define HALF_OVFL "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1\n s_nop 7\n"
K(mixlo_ovfl, 0xa55a5aa5, { asm volatile(SET HALF_OVFL "v_fma_mixlo_f16 %0, -|%1|, %2, %3"
    : "+v"(r) : "v"(x.f), "v"(x.c), "v"(s2), [m]"s"(mode)); })
K(packed_ovfl, s2, { asm volatile(SET HALF_OVFL "v_pk_fmac_f16 %0, %1, %2"
    : "+v"(r) : "v"(x.f), "v"(x.c), [m]"s"(mode)); })
