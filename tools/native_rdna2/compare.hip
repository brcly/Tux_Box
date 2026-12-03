// The f32 compares, one per lane, for tools/native_rdna2/check_compare.py.
// Same record layout and host interface as float.hip: S0 is f and S1 is c. Each
// kernel writes 1 where the condition holds and 0 where it does not. The kernels
// are wave32, the default for gfx1030, so a lane mask is one SGPR. Operands: %0 the
// result, %1 a lane mask, %2 MODE, %3 S0, %4 S1.
#include <hip/hip_runtime.h>
#include <cstdint>

struct In { uint64_t a, b; uint32_t c, f; };

#define SET "s_setreg_b32 hwreg(HW_REG_MODE, 0, 10), %[m]\n s_nop 7\n"
#define K(op, body) extern "C" __global__ void k_##op(const In* in, uint64_t* out, uint32_t mode) { \
    int i = blockIdx.x * 64 + threadIdx.x; In x = in[i]; uint32_t r, k; body; out[i] = r; }
// The VOP3 form writes the lane mask to an SGPR, which v_cndmask_b32 reads back.
#define CMP(op) K(op, { asm volatile(SET #op "_e64 %[k], %3, %4\n v_cndmask_b32_e64 %0, 0, 1, %[k]" \
    : "=v"(r), [k]"=&s"(k) : [m]"s"(mode), "v"(x.f), "v"(x.c)); })
// v_cmpx writes EXEC and, on GFX10, nothing else: the 1 is written only in the lanes
// where the condition holds. EXEC is restored before the store.
#define CMPX(op) K(op, { asm volatile("s_mov_b32 %[k], exec_lo\n v_mov_b32 %0, 0\n" SET #op "_e64 %3, %4\n" \
    " v_mov_b32 %0, 1\n s_mov_b32 exec_lo, %[k]" : "=&v"(r), [k]"=&s"(k) : [m]"s"(mode), "v"(x.f), "v"(x.c)); })

CMP(v_cmp_f_f32)
CMP(v_cmp_lt_f32)
CMP(v_cmp_eq_f32)
CMP(v_cmp_le_f32)
CMP(v_cmp_gt_f32)
CMP(v_cmp_lg_f32)
CMP(v_cmp_ge_f32)
CMP(v_cmp_o_f32)
CMP(v_cmp_u_f32)
CMP(v_cmp_nge_f32)
CMP(v_cmp_nlg_f32)
CMP(v_cmp_ngt_f32)
CMP(v_cmp_nle_f32)
CMP(v_cmp_neq_f32)
CMP(v_cmp_nlt_f32)
CMP(v_cmp_tru_f32)
CMP(v_cmp_class_f32)
CMPX(v_cmpx_f_f32)
CMPX(v_cmpx_lt_f32)
CMPX(v_cmpx_eq_f32)
CMPX(v_cmpx_le_f32)
CMPX(v_cmpx_gt_f32)
CMPX(v_cmpx_lg_f32)
CMPX(v_cmpx_ge_f32)
CMPX(v_cmpx_o_f32)
CMPX(v_cmpx_u_f32)
CMPX(v_cmpx_nge_f32)
CMPX(v_cmpx_nlg_f32)
CMPX(v_cmpx_ngt_f32)
CMPX(v_cmpx_nle_f32)
CMPX(v_cmpx_neq_f32)
CMPX(v_cmpx_nlt_f32)
CMPX(v_cmpx_tru_f32)
CMPX(v_cmpx_class_f32)
