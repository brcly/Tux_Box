// Workgroups of 64 with two native wave32s. Cross-lane inputs differ by lane and wave.
#include <hip/hip_runtime.h>
#include <cstdint>

struct In { uint64_t a, b; uint32_t c, f; };
// An odd SGPR compare destination identifies wave32 in a standalone ISA program.
#define SET "s_setreg_b32 hwreg(HW_REG_MODE, 0, 10), %[m]\n s_nop 7\n v_cmp_eq_u32_e64 s3, 0, 0\n"
#define K(name, body) extern "C" __global__ void k_##name(const In* in, uint64_t* out, uint32_t mode) { \
    int i = blockIdx.x * 64 + threadIdx.x; In x = in[i]; uint32_t r, k, s2 = (uint32_t)x.b; body; out[i] = r; }
#define V(name, body) K(name, asm volatile(SET body : "=&v"(r) : "v"(x.f), "v"(x.c), [m]"s"(mode) : "s3"))
V(copy_lane, "v_mov_b32 %0, %1")
V(dpp_quad, "v_mov_b32_dpp %0, %1 quad_perm:[3,2,1,0]")
V(dpp_row_mirror, "v_mov_b32_dpp %0, %1 row_mirror")
V(ds_bpermute, "ds_bpermute_b32 %0, %2, %1\n s_waitcnt lgkmcnt(0)")
V(ds_swizzle, "ds_swizzle_b32 %0, %1 offset:0x041b\n s_waitcnt lgkmcnt(0)")
#define S(name, body) K(name, asm volatile(SET body : "=&v"(r), [k]"=&s"(k) : "v"(x.f), "v"(x.c), [m]"s"(mode) : "s3", "vcc", "scc"))
S(readfirstlane, "v_readfirstlane_b32 %[k], %2\n v_mov_b32 %0, %[k]")
S(readlane, "v_readlane_b32 %[k], %2, 13\n v_mov_b32 %0, %[k]")
// Read the entire compare mask as scalar data and broadcast it to every lane.
S(ballot_sgpr, "v_cmp_ne_u32_e64 %[k], 0, %2\n v_mov_b32 %0, %[k]")
S(ballot_vcc, "v_cmp_ne_u32_e64 vcc_lo, 0, %2\n v_mov_b32 %0, vcc_lo")
// Some waves take the branch, others mask off just the odd or even lanes.
S(exec_branch, "v_mov_b32 %0, 0\n v_cmp_ne_u32_e64 vcc_lo, 0, %2\n s_and_saveexec_b32 %[k], vcc_lo\n"
  " s_cbranch_execz 1\n v_mov_b32_e32 %0, %3\n s_mov_b32 exec_lo, %[k]")
// Each lane owns one LDS word. After the barrier it reads its neighbour's result.
#define LDS(name, operation) K(name, { __shared__ volatile uint32_t scratch[64]; \
    uint32_t address = (uint32_t)(uintptr_t)&scratch[threadIdx.x]; \
    asm volatile(SET "ds_write_b32 %2, %1\n s_waitcnt lgkmcnt(0)\n" operation \
        "s_barrier\n v_xor_b32 %0, 4, %2\n ds_read_b32 %0, %0\n s_waitcnt lgkmcnt(0)" \
        : "=&v"(r) : "v"(x.f), "v"(address), [m]"s"(mode) : "s3", "memory"); })
LDS(lds_neighbour, "")
LDS(lds_add, "ds_add_u32 %2, %1\n s_waitcnt lgkmcnt(0)\n")

// Compiler-recognized wave32 reduction. Fixed temporaries leave the input
// operand untouched and make the result independent of VGPR allocation.
#define REDUCE(name, op, init, neutral) K(name, asm volatile(SET \
    "s_or_saveexec_b32 s4, -1\n" init "v_cndmask_b32_e64 v10, " neutral ", %1, s4\n" \
    #op "_dpp v10, v10, v10 dpp8:[1,0,3,2,5,4,7,6]\n" \
    #op "_dpp v10, v10, v10 dpp8:[2,2,0,0,6,6,4,4]\n" \
    #op "_dpp v10, v10, v10 dpp8:[4,4,4,4,0,0,0,0]\n" \
    #op "_dpp v10, v10, v10 row_mirror\n v_permlanex16_b32 v11, v10, 0, 0\n" \
    #op " v10, v11, v10\n v_readlane_b32 s7, v10, 0\n s_mov_b32 exec_lo, s4\n v_mov_b32 %0, s7" \
    : "=&v"(r) : "v"(x.f), [m]"s"(mode) : "v10", "v11", "s3", "s4", "s7", "scc"))
REDUCE(reduce_min_f32, v_min_f32, "v_mov_b32 v10, 0x7f800000\n", "v10")
REDUCE(reduce_max_f32, v_max_f32, "v_mov_b32 v10, 0xff800000\n", "v10")
REDUCE(reduce_add_f32, v_add_f32, "", "0")

// Each wave selects its own MODE from the input buffer.
K(dynamic_fma_f32, asm volatile(SET "v_readfirstlane_b32 s1, %3\n"
    " s_setreg_b32 hwreg(HW_REG_MODE, 0, 10), s1\n s_nop 7\n v_fma_f32 %0, %1, %2, %1"
    : "=&v"(r) : "v"(x.f), "v"(s2), "v"(x.c), [m]"s"(mode) : "s1", "s3"))

// Vary FP16_OVFL as well as the low MODE fields between waves in one dispatch.
#define HALF_WAVE(name, op) K(name, asm volatile(SET "v_readfirstlane_b32 s1, %3\n" \
    " s_setreg_b32 hwreg(HW_REG_MODE, 0, 10), s1\n s_lshr_b32 s1, s1, 23\n" \
    " s_setreg_b32 hwreg(HW_REG_MODE, 23, 1), s1\n s_nop 7\n v_mov_b32 %0, %2\n" op \
    : "=&v"(r) : "v"(x.f), "v"(s2), "v"(x.c), [m]"s"(mode) : "s1", "s3", "scc"))
HALF_WAVE(dynamic_mixhi, "v_fma_mixhi_f16 %0, %1, %2, %1 clamp")
HALF_WAVE(dynamic_packed, "v_pk_fmac_f16 %0, %1, %2")
