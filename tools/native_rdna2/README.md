# Native RDNA2 reference checks

These files run single RDNA2 instructions natively on a gfx1030 GPU (RX 6800/6900/6950 series), or another RDNA2 card told to report itself as one, so a reference model can be compared with the hardware itself instead of only with the ISA documentation or LLVM.

`kernels.hip` has one kernel per instruction. Each lane reads a synthetic input record, writes MODE[9:0] with `s_setreg_b32`, executes the instruction and stores the result. `host.c` loads the code object through the HSA runtime and runs a kernel once for each MODE value. It does not use the HIP runtime, because some packaged HIP runtimes fault while loading code objects.

`check_model.py` runs every instruction under all 1024 MODE values and works out which MODE bits change any result. It then compares the reference model of `tools/check_f64_modes_gpu.py` on every combination of those bits:

```
python tools/native_rdna2/check_model.py --work build/native-rdna2 --output build/native-rdna2.json
```

It needs ROCm (`hipcc`, `clang-offload-bundler` and `libhsa-runtime64`), by default under `/opt/rocm`. [Example receipt](../../evidence/native-rdna2-f64-modes.json)

`sad.hip` and `check_sad.py` do the same for the byte SAD forms (`v_msad_u8`, `v_qsad_pk_u16_u8`, `v_mqsad_pk_u16_u8`, `v_mqsad_u32_u8`). They compare the model of `tools/check_byte_sad_gpu.py` under MODE 0 and 0x3ff:

```
python tools/native_rdna2/check_sad.py --work build/native-rdna2-sad --output build/native-rdna2-sad.json
```

[Example receipt](../../evidence/native-rdna2-byte-sad.json)

`half.hip` and `check_half.py` do the same for the f16 frexp and ldexp forms and the normalized 16-bit packs, against the model of `tools/check_half_exact_gpu.py`:

```
python tools/native_rdna2/check_half.py --work build/native-rdna2-half --output build/native-rdna2-half.json
```

[Example receipt](../../evidence/native-rdna2-half.json)

`float.hip` and `check_float.py` do the same for the float arithmetic family: `v_add_f32` to `v_cvt_u32_f32`, the mixed and packed f16 multiply-adds, and the DX9 forms gfx1030 assembles (`v_mul_legacy_f32`, `v_fmac_legacy_f32`, `v_fma_legacy_f32`). Its inputs are those of the Vulkan receipt below, so the two routes can be compared. It compares `rdna2_float.py`, the exact model of `ieee_float.py` plus the card's documented departures, on every combination of the MODE bits that matter, and keeps a hash of each combination's results and the words under MODE 0xc0, so `tests/test_native_rdna2_float.py` can check them without a GPU:

```
python tools/native_rdna2/check_float.py --work build/native-rdna2-float --output build/native-rdna2-float.json
```

[Example receipt](../../evidence/native-rdna2-float.json)

`float_forms.hip` and `check_float_forms.py` do the same for the VOP3 result and source modifiers: CLAMP, the output modifiers `mul:2`, `mul:4` and `div:2` alone and with CLAMP, abs and neg, and the VOP3P clamp bit of the mixed multiply-adds. They reuse `check_float.py`'s runner, over its inputs plus lanes aimed at the modifiers. The model is `rdna2_float.form()`. The receipt keeps, for each form, the MODE bits that matter, hashes and a few cases under MODE `0xc0` with each value of DX10 clamp and IEEE. `tests/test_native_rdna2_float_forms.py` checks the model against it without a GPU:

```
python tools/native_rdna2/check_float_forms.py --work build/native-rdna2-float-forms --output build/native-rdna2-float-forms.json
```

[Example receipt](../../evidence/native-rdna2-float-forms.json)

`approx.hip` and `check_approx.py` do the same for the instructions the ISA document specifies only to a precision bound: `v_rcp_f32`, `v_rcp_iflag_f32`, `v_rsq_f32`, `v_sqrt_f32`, `v_log_f32`, `v_exp_f32`, `v_sin_f32`, `v_cos_f32`, the f16 forms of the first seven, and `v_ldexp_f32`. They reuse `check_float.py`'s runner and the kernel body of `float.hip`. The inputs are in `approx_inputs.py`: a fixed f32 set (edge values, every power of two and its neighbors, values around 1, exact squares, the exp thresholds, eighth and sixteenth turns, large angles and a seeded random block), every exponent that matters for ldexp, all 65,536 halves, and dense sweeps of every float in one or two binades, which run under the combinations of the MODE bits that matter. The model is `rdna2_float.approx()`: exact for the f16 forms and ldexp, and for the f32 forms exact where the card's word is fixed and held to `rdna2_float.within()`'s bound elsewhere. The receipt keeps hashes, error statistics, a special-case table and the words of a fixed subset under MODE `0xc0`. `tests/test_native_rdna2_approx.py` checks the model against it without a GPU. A full run took five minutes on an RX 6700 XT, most of it measuring the sweeps; `--no-sweeps` and `--only` shorten it:

```
python tools/native_rdna2/check_approx.py --work build/native-rdna2-approx --output build/native-rdna2-approx.json
```

[Example receipt](../../evidence/native-rdna2-approx.json)

`arith64.hip` and `check_translated.py` compare the translation with the card directly, without a model: the f64 add, multiply and fused multiply-add, the division steps (`v_div_scale`, `v_div_fmas` and `v_div_fixup` in each width), `v_trig_preop_f64`, `v_rcp_f64`, `v_rsq_f64`, `v_sqrt_f64` and the f16 dot products, with each VOP3P modifier of `v_dot2_f32_f16`. Each kernel runs natively under all 1024 MODE values over 4,096 seeded records: random and edge values, sums and products near the smallest normal, quotients whose exponents are far apart or sit on the division scaling boundaries, and dot products whose products cancel. Then one LLVM-assembled program with every form is translated for each of 23 MODE values, among them every round mode with denormals flushed, run through D3D12 over every record, and every result word is compared with the native one. The receipt counts the differing words per form, with examples; `--differing` lists every one. `v_rcp_f64`, `v_rsq_f64` and `v_sqrt_f64` are approximate on the card, so their words may differ, but only within the ISA document's bound of 2^29 units in the last place: the same class and sign, and a relative difference of at most 2^-23. Words beyond it fail. Measured, the card stays within 2^-24.2 of the correctly rounded result, ignores MODE's rounding field for these three, and gives an infinity for every overflow. The run needs ROCm and Proton and took under a minute on an RX 6950 XT:

```
python tools/native_rdna2/check_translated.py --emitter EMITTER --llvm-mc llvm-mc --dxc DXC --dxv DXV \
    --provider PROVIDER --proton PROTON --prefix PREFIX --compiler-dir WINDOWS_DXC --adapter 1002:73a5 \
    --work build/native-arith64 --output build/native-arith64.json
```

`EMITTER` is the `packed_integer` example of the shader compiler. [Example receipt](../../evidence/native-rdna2-translated-arith64.json). Every form but the three approximate ones matches the card in every word, and those three stay within their bound.

`check_direct.py` checks the translator's direct path, which writes DXIL without HLSL or DXC, against the card in the same way. It runs a family's kernels natively under all 1024 MODE values, then has the direct path emit DXIL for each combination of the bits that changed a native result, with the same register inputs and workgroup geometry, and runs it through D3D12. Fixed results must match in every word; the approximate f32 and f64 instructions are held to the bounds above. `--family` picks the kernels: `float`, `compare`, `float_forms`, `approx`, `half`, `integer` (`integer.hip`) and `group` (`group.hip`), or `arith64`, `f64_modes` and `sad`, whose wider records `direct_wide.py` lays out. It needs ROCm for the native half and Proton with the harness config (`build/shader-harness.json`) for the D3D12 half:

```
python tools/native_rdna2/check_direct.py --adapter amd --work build/native-direct --output build/native-direct.json
```

`--f64-host` translates for a host with IEEE-754 doubles (D3D12 `DoublePrecisionFloatShaderOps`), as `xshader --f64-host` does: `v_add_f64` becomes a native `double` add under each MODE value that rounds f64 to nearest even and keeps f64 denormals, and stays the integer helper under the others. The check fails if a program takes the other path. `--edge-pairs` first adds every ordered pair of signed zeros, denormals, the smallest normals, units, the largest finite values, infinities, and quiet and signaling NaNs with payloads, which the seeded records rarely pair up.

`host.c` looks for a gfx1030 agent. Other RDNA2 parts (gfx1031 to gfx1036, such as the RX 6700 XT) have the same instruction set, and HSA reports them as gfx1030 when `HSA_OVERRIDE_GFX_VERSION=10.3.0` is set. `check_float.py`, `check_float_forms.py` and `check_approx.py` read each GPU's `gfx_target_version` from `/sys/class/kfd/kfd/topology/nodes` and set it for their runs when no gfx1030 is present, and the receipt says so. Set it yourself for the other scripts.

`vulkan_float.py` takes another route, which needs no ROCm: GLSL compute shaders compiled by the card's Vulkan driver (RADV), run by the headless runner `vulkan.c`, for the float arithmetic family under each SPIR-V float mode. It refuses to record unless the driver's disassembly holds the instruction, and saves the raw output words, which `tests/test_native_rdna2_vulkan.py` compares with an exact IEEE-754 model and with the models of `tools/check_basic_alu_gpu.py`, with no GPU:

```
python tools/native_rdna2/vulkan_float.py verify
```

[Receipt](../../evidence/native-rdna2-vulkan-float.json). It is a second, independent witness for the same family: the instructions as the driver's own compiler emits them, under the float modes a Vulkan shader can ask for.

`vulkan_approx.py` does the same for the approximate instructions, over `check_approx.py`'s inputs and sweeps, and keeps the instructions the driver put between the shader's load and its store: a multiply by 1/(2π) before a sine or cosine, and under `DenormPreserve` a scaling of denormal sources around `v_rcp_f32`, `v_rsq_f32`, `v_sqrt_f32` and `v_log_f32`. The receipt keeps a hash of each run's words and the words of the f32 forms; `tests/test_native_rdna2_vulkan_approx.py` sets the hashes against those of the ROCm receipt and models the sequences, with no GPU. `--words DIR` also saves every run's raw words, to compare two cards, and `--not-rdna2` records on a card of another generation. A full run took 14 seconds on an RX 6700 XT:

```
python tools/native_rdna2/vulkan_approx.py verify
```

[Receipt](../../evidence/native-rdna2-vulkan-approx.json)

`compare.hip` and `check_compare.py` do the same for the f32 compares, a family the recorded shaders use widely that had no native reference: `v_cmp_*_f32` for all sixteen conditions and `v_cmp_class_f32`, and the `v_cmpx_*_f32` forms, which write EXEC instead. Each kernel writes 1 where the condition holds. The conditions read `vulkan_float.py`'s f32 inputs; `v_cmp_class_f32` reads every edge value against every class bit. The model is `rdna2_float.compare()`. Measured on an RX 6700 XT: a compare reads a denormal source as a zero where MODE flushes f32 denormal sources, but `v_cmp_class_f32` classes a denormal as a denormal under every MODE. `tests/test_native_rdna2_compare.py` checks the model against the receipt without a GPU:

```
python tools/native_rdna2/check_compare.py --work build/native-rdna2-compare --output build/native-rdna2-compare.json
```

[Example receipt](../../evidence/native-rdna2-compare.json)

`vulkan_compare.py` takes the Vulkan route for the same family. GLSL cannot name most conditions, so where the driver's compiler emits a different compare the receipt says which and keeps no results for that entry. It has 15 entries, run under each of the five SPIR-V float modes: fourteen conditions, and `isinf(a)` for `v_cmp_class_f32`. It has none for `f`, `tru` or the `v_cmpx` forms. On an RX 6700 XT (RADV, Mesa 26.3.1), ten entries held their instruction under all five modes: `lt`, `eq`, `lg`, `ge`, `o`, `u`, `nge`, `nlg`, `neq` and `nlt`. For the other five, ACO emitted another compare under all five modes: `v_cmp_ge_f32` for `v_cmp_le_f32`, `v_cmp_lt_f32` for `v_cmp_gt_f32`, `v_cmp_nge_f32` for `v_cmp_nle_f32`, `v_cmp_nlt_f32` for `v_cmp_ngt_f32`, and `v_cmp_eq_f32` for `v_cmp_class_f32`. Only `check_compare.py` covers those five. `tests/test_native_rdna2_compare.py` compares the recorded results with the model, with no GPU:

```
python tools/native_rdna2/vulkan_compare.py verify
```

[Receipt](../../evidence/native-rdna2-vulkan-compare.json)
