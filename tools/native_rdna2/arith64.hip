// f64 arithmetic, the division steps, v_trig_preop_f64, the f64 reciprocal
// and roots, and the f16 dot products with their modifiers, one result per kernel, for
// tools/native_rdna2/check_translated.py. Same record layout and host
// interface as kernels.hip. The f64 sources are a, b and s2 = c | f << 32;
// the f32 and f16 sources are the low words of a, b and s2, and the
// v_trig_preop_f64 segment is c. A kernel ending in _vcc stores the lane's
// VCC bit after the instruction.
#include <hip/hip_runtime.h>
#include <cstdint>

struct In { uint64_t a, b; uint32_t c, f; };

#define SET "s_setreg_b32 hwreg(HW_REG_MODE, 0, 10), %[m]\n s_nop 7\n"
#define K(op, body) extern "C" __global__ void k_##op(const In* in, uint64_t* out, uint32_t mode) { \
    int i = blockIdx.x * 64 + threadIdx.x; In x = in[i]; uint64_t s2 = x.c | (uint64_t)x.f << 32; \
    uint32_t a32 = (uint32_t)x.a, b32 = (uint32_t)x.b, c32 = x.c; uint64_t r = 0; uint32_t r32 = 0; \
    (void)s2; (void)a32; (void)b32; (void)c32; (void)r32; body; out[i] = r; }

#define F64_1(op) K(op, { asm volatile(SET #op " %0, %1" : "=&v"(r) : "v"(x.a), [m]"s"(mode)); })
#define F64_2(op) K(op, { asm volatile(SET #op " %0, %1, %2" : "=&v"(r) : "v"(x.a), "v"(x.b), [m]"s"(mode)); })
#define F64_3(op) K(op, { asm volatile(SET #op " %0, %1, %2, %3" : "=&v"(r) : "v"(x.a), "v"(x.b), "v"(s2), [m]"s"(mode)); })
#define F32_3(op) K(op, { asm volatile(SET #op " %0, %1, %2, %3" : "=&v"(r32) : "v"(a32), "v"(b32), "v"(c32), [m]"s"(mode)); r = r32; })

F64_2(v_add_f64)
F64_2(v_mul_f64)
F64_3(v_fma_f64)
F64_3(v_div_fixup_f64)
F64_1(v_rcp_f64)
F64_1(v_rsq_f64)
F64_1(v_sqrt_f64)
K(v_trig_preop_f64, { asm volatile(SET "v_trig_preop_f64 %0, %1, %2" : "=&v"(r) : "v"(x.a), "v"(c32), [m]"s"(mode)); })
F32_3(v_div_fixup_f32)
// The f16 form writes the low half; the destination starts as 0.
K(v_div_fixup_f16, { asm volatile(SET "v_div_fixup_f16 %0, %1, %2, %3" : "+v"(r32) : "v"(a32), "v"(b32), "v"(c32), [m]"s"(mode)); r = r32; })
// The VOP3P modifiers: op_sel and op_sel_hi pick the halves, neg_lo and neg_hi negate, clamp.
#define DOT2M(name, mods) K(v_dot2_f32_f16_##name, { asm volatile(SET "v_dot2_f32_f16 %0, %1, %2, %3 " mods \
    : "=&v"(r32) : "v"(a32), "v"(b32), "v"(c32), [m]"s"(mode)); r = r32; })
DOT2M(os100, "op_sel:[1,0,0]")
DOT2M(os010, "op_sel:[0,1,0]")
DOT2M(os001, "op_sel:[0,0,1]")
DOT2M(osh011, "op_sel_hi:[0,1,1]")
DOT2M(osh101, "op_sel_hi:[1,0,1]")
DOT2M(osh110, "op_sel_hi:[1,1,0]")
DOT2M(nl100, "neg_lo:[1,0,0]")
DOT2M(nl010, "neg_lo:[0,1,0]")
DOT2M(nl001, "neg_lo:[0,0,1]")
DOT2M(nh100, "neg_hi:[1,0,0]")
DOT2M(nh010, "neg_hi:[0,1,0]")
DOT2M(nh001, "neg_hi:[0,0,1]")
DOT2M(clamp, "clamp")
DOT2M(all, "op_sel:[1,1,1] op_sel_hi:[0,0,0] neg_lo:[1,1,1] neg_hi:[1,1,1] clamp")
// D = S2 + S0.lo * S1.lo + S0.hi * S1.hi, accumulating into the destination.
// The VOP3P form, which shares the translation's f16 dot helper: D = S2 + the same products.
F32_3(v_dot2_f32_f16)
K(v_dot2c_f32_f16, { r32 = c32; asm volatile(SET "v_dot2c_f32_f16 %0, %1, %2" : "+v"(r32) : "v"(a32), "v"(b32), [m]"s"(mode)); r = r32; })

// Division scaling as compilers use it: the numerator form (S0 = S2 = a) and
// the denominator form (S0 = S1 = b), each with its VCC result.
#define SCALE64(name, s0, s1, s2v) \
K(name, { asm volatile(SET "v_div_scale_f64 %0, vcc_lo, %1, %2, %3" : "=&v"(r) : "v"(s0), "v"(s1), "v"(s2v), [m]"s"(mode) : "vcc"); }) \
K(name##_vcc, { uint64_t d; asm volatile(SET "v_div_scale_f64 %1, vcc_lo, %2, %3, %4\n v_cndmask_b32 %0, 0, 1, vcc_lo" \
    : "=&v"(r32), "=&v"(d) : "v"(s0), "v"(s1), "v"(s2v), [m]"s"(mode) : "vcc"); r = r32; })
#define SCALE32(name, s0, s1, s2v) \
K(name, { asm volatile(SET "v_div_scale_f32 %0, vcc_lo, %1, %2, %3" : "=&v"(r32) : "v"(s0), "v"(s1), "v"(s2v), [m]"s"(mode) : "vcc"); r = r32; }) \
K(name##_vcc, { uint32_t d; asm volatile(SET "v_div_scale_f32 %1, vcc_lo, %2, %3, %4\n v_cndmask_b32 %0, 0, 1, vcc_lo" \
    : "=&v"(r32), "=&v"(d) : "v"(s0), "v"(s1), "v"(s2v), [m]"s"(mode) : "vcc"); r = r32; })
SCALE64(v_div_scale_f64_num, x.a, x.b, x.a)
SCALE64(v_div_scale_f64_den, x.b, x.b, x.a)
SCALE32(v_div_scale_f32_num, a32, b32, a32)
SCALE32(v_div_scale_f32_den, b32, b32, a32)

// The fused multiply-add of the division step, with VCC clear and set.
#define FMAS(name, vcc) \
K(name, { asm volatile(SET "s_mov_b32 vcc_lo, " #vcc "\n v_div_fmas_f64 %0, %1, %2, %3" \
    : "=&v"(r) : "v"(x.a), "v"(x.b), "v"(s2), [m]"s"(mode) : "vcc"); })
#define FMAS32(name, vcc) \
K(name, { asm volatile(SET "s_mov_b32 vcc_lo, " #vcc "\n v_div_fmas_f32 %0, %1, %2, %3" \
    : "=&v"(r32) : "v"(a32), "v"(b32), "v"(c32), [m]"s"(mode) : "vcc"); r = r32; })
FMAS(v_div_fmas_f64_vcc0, 0)
FMAS(v_div_fmas_f64_vcc1, -1)
FMAS32(v_div_fmas_f32_vcc0, 0)
FMAS32(v_div_fmas_f32_vcc1, -1)
