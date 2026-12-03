import unittest

from tools.check_basic_alu_gpu import (COMPARES, FLOAT_COMPARES, FLOAT_EDGE, FLOAT_TRIPLES, FLOATS, LEGACY, MAD_ROUNDED_TWICE, MIX,
                                       NAN_SOURCE, NVIDIA_DENORMAL, NVIDIA_NAN, OPERATIONS, ROUNDED_ONCE, ROUNDED_TWICE,
                                       SCALAR, Float, Native, chunks_of, count, fused, is_float, matches, results,
                                       count_tolerated, tolerated_as)


class AluReferenceTests(unittest.TestCase):
    # Hand-computed values, independent of the model's formulas.
    def test_shift_add_carry_counts_shifted_out_bits(self):
        self.assertEqual(results("s_lshl1_add_u32", [0x80000000, 2, 0]), [2, 1])
        self.assertEqual(results("s_lshl4_add_u32", [1, 2, 0]), [18, 0])

    def test_bit_operations(self):
        self.assertEqual(results("v_ffbh_u32", [1, 0, 0]), [31])
        self.assertEqual(results("v_ffbl_b32", [0, 0, 0]), [0xffffffff])
        self.assertEqual(results("v_alignbit_b32", [0x1, 0x80000000, 31]), [3])

    def test_float_rules(self):
        quiet = 0x7fc00000
        self.assertTrue(FLOATS["v_min_f32"][1](quiet, 0x3f800000, 0).matches(0x3f800000))
        self.assertEqual(results("v_cvt_i32_f32", [quiet, 0, 0]), [0])
        self.assertEqual(results("v_cvt_u32_f32", [0xbf800000, 0, 0]), [0])
        self.assertEqual(results("v_cvt_i32_f32", [0x4f800000, 0, 0]), [0x7fffffff])
        # 1 + 2^-24 squared rounds differently when rounded once.
        self.assertEqual(fused(0x3f800001, 0x3f800001, 0xbf800002), 0x28800000)

    def test_expected_floats_allow_only_what_the_console_leaves_open(self):
        self.assertTrue(Float(0x7fc00000).matches(0xffc00001))
        self.assertTrue(Float(0x00000001).matches(0))
        self.assertFalse(Float(0x00000000).matches(0x80000000))
        self.assertTrue(Float(0x00000000, any_zero=True).matches(0x80000000))
        self.assertTrue(Float(0x3f800000, ulps=1).matches(0x3f800001))
        self.assertFalse(matches(0x3f800001, Float(0x3f800000)))

    def test_floats_follow_the_native_reference_under_mode_0c0(self):
        one, quiet = 0x3f800000, 0x7fc00000
        # Denormal sources read as zeros, and -0 is below +0.
        self.assertEqual(results("v_ceil_f32", [0x00000001, 0, 0])[0].bits, 0)
        self.assertEqual(results("v_add_f32", [0x00000001, 0, 0])[0].bits, 0)
        self.assertFalse(results("v_min_f32", [0, 0x80000000, 0])[0].matches(0))
        # A signaling NaN comes back unquieted; another NaN source passes, by name.
        self.assertEqual(results("v_add_f32", [0x7f800001, one, 0])[0].bits, 0x7f800001)
        nan = results("v_add_f32", [quiet, 0xffc12345, 0])[0]
        self.assertEqual((nan.bits, nan.reason(0xffc12345), nan.matches(0x7fc00001)), (quiet, NAN_SOURCE, False))
        # One rounding: 2^127 * 2^127 - inf is -inf, not the NaN of inf - inf.
        self.assertEqual(results("v_fma_f32", [0x7f000000, 0x7f000000, 0xff800000])[0].bits, 0xff800000)
        # RDNA 1's v_mad_f32 rounds twice; the console's may round once.
        mad = results("v_mad_f32", [0x3f800001, 0x3f800001, 0xbf800002])[0]
        self.assertEqual((mad.bits, mad.reason(0x28800000)), (0, ROUNDED_ONCE))
        # A model of an instruction the reference didn't run may see a denormal flushed or kept.
        self.assertTrue(results("v_rcp_f32", [0x00400000, 0, 0])[0].matches(0x7f800000))
        # A NaN expectation takes the alternatives it lists.
        self.assertTrue(Float(quiet, also=(0xff800000,)).matches(0xff800000))

    def test_unordered_comparisons(self):
        quiet = 0x7fc00000
        self.assertEqual(results("v_cmp_lt_f32", [quiet, 0, 0]), [0])
        self.assertEqual(results("v_cmp_nlt_f32", [quiet, 0, 0]), [1])
        self.assertEqual(results("v_cmp_lg_f32", [quiet, 0, 0]), [0])
        self.assertEqual(results("v_cmp_neq_f32", [quiet, 0, 0]), [1])

    def test_each_shader_holds_one_kind_of_input(self):
        names = [*OPERATIONS, *SCALAR, *COMPARES, *FLOATS, *FLOAT_COMPARES]
        chunks = list(chunks_of(names))
        self.assertEqual(sorted(n for chunk in chunks for n in chunk), sorted(names))
        for chunk in chunks:
            self.assertEqual(len({is_float(name) for name in chunk}), 1)
            self.assertLessEqual(sum(count(name) for name in chunk), 8)


NVIDIA_NAMES = {NVIDIA_NAN, NVIDIA_DENORMAL}


def lanes():
    """Float lanes shaped like the check's, not the same ones: each edge value rotated through the three
    sources at offsets 0, 1 and 5 (the check uses 0, 7 and 14), then the triples."""
    for index, x in enumerate(FLOAT_EDGE):
        yield x, FLOAT_EDGE[(index + 1) % len(FLOAT_EDGE)], FLOAT_EDGE[(index + 5) % len(FLOAT_EDGE)]
    yield from FLOAT_TRIPLES


class NvidiaHostTests(unittest.TestCase):
    # Lanes and words named in a test are hand-copied, not computed from the models; the sweep in
    # test_amd_results_stay_exact and the fused word below are computed.
    def test_a_canonical_nan_passes_on_nvidia_only_and_is_counted_by_name(self):
        for name in ("v_add_f32", "v_sub_f32"):
            want = results(name, [0x4f000000, 0x7fc00000, 0xffc12345])[0]
            self.assertEqual(want.bits, {"v_add_f32": 0x7fc00000, "v_sub_f32": 0xffc00000}[name], name)
            self.assertEqual(want.reason(0x7fffffff, nvidia=True), NVIDIA_NAN, name)
            self.assertFalse(want.matches(0x7fffffff), name)
            self.assertFalse(matches(0x7fffffff, want))
            self.assertTrue(matches(0x7fffffff, want, nvidia=True))
        # v_sub_f32 wants 0xffc00000; the other NaN source, 0x7fc00000, is still named for it.
        sub = results("v_sub_f32", [0x4f000000, 0x7fc00000, 0xffc12345])[0]
        self.assertEqual(sub.reason(0x7fc00000, nvidia=True), NAN_SOURCE)
        self.assertEqual(sub.reason(0x7fc00000), NAN_SOURCE)
        add = results("v_add_f32", [0x4f000000, 0x7fc00000, 0xffc12345])[0]
        self.assertEqual(add.bits, 0x7fc00000)
        # No blanket NaN slack: another payload or sign is still wrong on NVIDIA.
        for word in (0x7fc00001, 0xffc00000, 0x7f800001, 0x7f800000, 0):
            self.assertFalse(add.matches(word, nvidia=True), hex(word))
        # An existing name wins.
        both = results("v_add_f32", [0x7fc00000, 0xffc12345, 0])[0]
        self.assertEqual(both.reason(0xffc12345, nvidia=True), NAN_SOURCE)
        self.assertEqual(both.reason(0xffc12345), NAN_SOURCE)
        self.assertEqual(both.reason(0x7fffffff, nvidia=True), NVIDIA_NAN)

    def test_half_results_take_the_half_canonical_nan_only(self):
        for name in ("v_fma_mixlo_f16@hhh", "v_fma_mixhi_f16@hhh"):
            want = results(name, [0, 0xc0200000, 0xff7fffff])[0]
            self.assertEqual(want.bits, 0x0000ff7f, name)
            self.assertTrue(want.matches(0x7fff, nvidia=True), name)
        want = results("v_fma_mixlo_f16@hhh", [0x7e000000, 0x3c000000, 0x3c000000])[0]
        self.assertEqual(want.bits, 0x7e00)
        self.assertEqual(tolerated_as(0x7fff, want, True), NVIDIA_NAN)
        self.assertEqual(tolerated_as(0x7fff, want, False), None)
        self.assertFalse(want.matches(0x7fff))
        self.assertFalse(want.matches(0x7fffffff, nvidia=True))
        f32 = results("v_fma_mix_f32@lll", [0, 0xc0200000, 0xff7fffff])[0]
        self.assertTrue(f32.matches(0x7fffffff, nvidia=True))
        self.assertFalse(f32.matches(0x7fff, nvidia=True))

    def test_the_legacy_lanes_that_expect_a_number_take_a_canonical_nan_by_name(self):
        for name in ("v_mad_legacy_f32", "v_mac_legacy_f32"):
            want = results(name, [0x7f000000, 0x7f000000, 0xff800000])[0]
            self.assertEqual(want.bits, 0xff800000, name)
            self.assertEqual(want.reason(0x7fffffff, nvidia=True), NVIDIA_NAN, name)
            self.assertFalse(want.matches(0x7fffffff), name)
            self.assertEqual(want.reason(0xffc00000), ROUNDED_TWICE, name)
            self.assertFalse(want.matches(0x7fc00000, nvidia=True), name)
        # v_mac_legacy_f32 keeps the DX9 rule, so infinity times zero has no NaN to stand in for.
        mac = results("v_mac_legacy_f32", [0x7f800000, 0, 0x3f800000])[0]
        self.assertEqual(mac.bits, 0x3f800000)
        self.assertEqual(mac.tolerances, ())
        self.assertFalse(mac.matches(0x7fffffff, nvidia=True))
        self.assertFalse(mac.matches(0xffc00000, nvidia=True))

    def test_a_denormal_source_read_as_it_is_passes_on_nvidia_only_and_is_counted_by_name(self):
        cases = (("v_min_f32", [0x7f7fffff, 1, 0xbfc00000], 0, 1),
                 ("v_max_f32", [0xff7fffff, 0x807fffff, 0x40200000], 0x80000000, 0x807fffff),
                 ("v_ceil_f32", [1, 0, 0], 0, 0x3f800000),
                 ("v_floor_f32", [0x807fffff, 0, 0], 0x80000000, 0xbf800000))
        for name, values, flushed, kept in cases:
            want = results(name, values)[0]
            self.assertEqual(want.bits, flushed, name)
            self.assertEqual(want.reason(kept, nvidia=True), NVIDIA_DENORMAL, name)
            self.assertFalse(want.matches(kept), name)
            self.assertFalse(matches(kept, want), name)
            self.assertEqual(want.reason(flushed, nvidia=True), None, name)

    def test_no_other_slack_on_nvidia(self):
        # Neither zero is allowed for the other.
        for word in (0, 0x80000000):
            want = results("v_min_f32", [0, 0x80000000, 0])[0]
            self.assertEqual(want.matches(word, nvidia=True), word == want.bits)
        # A denormal result or source is flushed where the reference says so, on NVIDIA too.
        self.assertFalse(results("v_add_f32", [1, 0, 0])[0].matches(1, nvidia=True))
        self.assertFalse(results("v_mul_f32", [0x7f7fffff, 1, 0])[0].matches(1, nvidia=True))
        self.assertFalse(results("v_trunc_f32", [1, 0, 0])[0].matches(1, nvidia=True))

    def test_an_unseen_fused_fault_fails_nothing_and_stays_expected_on_amd(self):
        lane = [0x3f800001, 0x3f800001, 0xbf800002]
        want = results("v_fma_f32", lane)[0]
        for nvidia in (False, True):
            self.assertIsNone(want.reason(want.bits, nvidia), nvidia)
        fused_off = next(w for r, ws in want.tolerances if r == MAD_ROUNDED_TWICE for w in ws)
        self.assertNotEqual(fused_off, want.bits)
        self.assertEqual(want.reason(fused_off, nvidia=False), MAD_ROUNDED_TWICE)
        self.assertEqual(want.reason(fused_off, nvidia=True), MAD_ROUNDED_TWICE)

    def test_amd_results_stay_exact(self):
        for table_name, table in (("FLOATS", FLOATS), ("LEGACY", LEGACY), ("MIX", MIX)):
            sampled = 0
            for name, (arity, model) in table.items():
                if not getattr(model, "native", False):
                    continue
                for lane in lanes():
                    want = model(*lane)
                    if not isinstance(want, Native):
                        continue
                    sampled += 1
                    where = (table_name, name, lane)
                    self.assertTrue(NVIDIA_NAMES.isdisjoint(r for r, _ in want.tolerances), where)
                    self.assertIsNone(want.reason(want.bits, nvidia=False), where)
                    canonical = 0x7fff if want.half else 0x7fffffff
                    allowed = {w for _, ws in want.tolerances for w in ws}
                    self.assertEqual(want.reason(canonical, nvidia=False) is not False,
                                     canonical in allowed or canonical == want.bits, where)
                    self.assertEqual(want.matches(canonical), want.matches(canonical, nvidia=False), where)
                    for word in allowed | {want.bits}:
                        self.assertEqual(want.matches(word), want.matches(word, nvidia=True), where)
            self.assertGreater(sampled, 100 if table_name != "FLOATS" else 1000, table_name)

    def test_amd_tolerances_are_those_before_the_nvidia_names(self):
        want = results("v_add_f32", [0x7fc00000, 0xffc12345, 0])[0]
        self.assertEqual([(r, sorted(ws)) for r, ws in want.tolerances], [(NAN_SOURCE, [0xffc12345])])
        want = results("v_mad_f32", [0x3f800001, 0x3f800001, 0xbf800002])[0]
        self.assertEqual([r for r, _ in want.tolerances], [ROUNDED_ONCE])

    def test_the_receipt_counts_the_nvidia_names(self):
        counted = {}
        for name, lane, got in (("v_sub_f32", [0x4f000000, 0x7fc00000, 0xffc12345], 0x7fffffff),
                                ("v_ceil_f32", [1, 0, 0], 0x3f800000),
                                ("v_ceil_f32", [0x3f800000, 0, 0], 0x3f800000)):
            count_tolerated(counted, name, got, results(name, lane)[0], True)
        self.assertEqual(counted, {"v_sub_f32": {NVIDIA_NAN: 1}, "v_ceil_f32": {NVIDIA_DENORMAL: 1}})
        # Off NVIDIA the same words are wrong, not tolerated.
        self.assertIsNone(tolerated_as(0x7fffffff, results("v_sub_f32", [0x4f000000, 0x7fc00000, 0xffc12345])[0], False))


if __name__ == "__main__":
    unittest.main()
