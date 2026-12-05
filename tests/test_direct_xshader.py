import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from tools.reference.scarlett_worker_fixture import uav_shader


class DirectCompute(unittest.TestCase):
    def test_uniform_branch_recovers_a_guarded_scalar_word(self):
        from tools.check_direct_raster import conditional_word_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("shader compiler unavailable")
        with TemporaryDirectory() as temp:
            source = Path(temp) / "pixel.dxbc"
            for narrow in (False, True):
                for mode in ("both", "guarded", "masked", "wqm", "reuse", "unsafe", "unsafe_reuse", "escape", "vote"):
                    with self.subTest(narrow=narrow, mode=mode):
                        source.write_bytes(conditional_word_program(narrow, mode))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(temp) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        if mode in ("unsafe", "unsafe_reuse", "escape", "vote"):
                            self.assertNotEqual(result.returncode, 0)
                            self.assertIn("unbound raster operand", result.stderr)
                        else:
                            self.assertEqual(result.returncode, 0, result.stderr)

    def test_remaining_mask_loop_reads_a_fixed_typed_srv(self):
        from tools.check_direct_raster import remaining_mask_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                with self.subTest(narrow=narrow):
                    source.write_bytes(remaining_mask_loop_program(narrow, typed_read=True))
                    result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_remaining_masks_flow_through_loop_header_phis(self):
        from tools.check_direct_raster import remaining_mask_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for empty in (False, True):
                    with self.subTest(narrow=narrow, empty=empty):
                        source.write_bytes(remaining_mask_loop_program(narrow, empty))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"escape": True}, {"widen": True}, {"undefined_driver": True}):
                source.write_bytes(remaining_mask_loop_program(**options))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_quad_range_reduction_respects_quad_and_control_flow_boundaries(self):
        from tools.check_direct_raster import quad_range_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for options in ({}, {"cross_quad": True}, {"jump_into_pair": True}, {"partial": True}, {"different_source": True}):
                    with self.subTest(narrow=narrow, options=options):
                        source.write_bytes(quad_range_program(narrow, **options))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if options else 0, result.stderr)

    def test_raster_full_word_packs_and_wave32_numeric_vcc_high(self):
        from tools.check_direct_raster import raster_byte_pack_program, wave32_scalar_hi_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            cases = [(f"pack{mode}", raster_byte_pack_program(mode), 0) for mode in range(4)]
            cases += [("wave32", wave32_scalar_hi_program(), 0), ("wave64", wave32_scalar_hi_program(False), 65)]
            for name, data, expected in cases:
                with self.subTest(name=name):
                    source.write_bytes(data)
                    result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, expected, result.stderr)

    def test_scalar_loop_execz_guards_cannot_reactivate_skipped_quads(self):
        from tools.check_direct_raster import masked_scalar_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for empty in (False, True):
                    with self.subTest(narrow=narrow, empty=empty):
                        source.write_bytes(masked_scalar_loop_program(narrow, guarded=True, empty=empty))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                source.write_bytes(masked_scalar_loop_program(narrow, guarded=True, widen_guard=True))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_scalar_loops_can_restore_and_reselect_exec_on_each_trip(self):
        from tools.check_direct_raster import masked_scalar_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for rounds in (0, 1, 3):
                    with self.subTest(narrow=narrow, rounds=rounds):
                        source.write_bytes(masked_scalar_loop_program(narrow, rounds))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_nested_scalar_loops_keep_separate_headers_and_round_counters(self):
        from tools.check_direct_raster import nested_counted_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for empty in (False, True):
                    for outer, inner in ((2, 3), (0, 3), (2, 0)):
                        with self.subTest(narrow=narrow, empty=empty, outer=outer, inner=inner):
                            source.write_bytes(nested_counted_loop_program(narrow, empty, outer, inner))
                            result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                    capture_output=True, text=True)
                            self.assertEqual(result.returncode, 0, result.stderr)

    def test_shrinking_loops_accept_temporary_masks_and_scalar_branches(self):
        from tools.check_direct_raster import shrinking_exec_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for form in ("cmpx", "save", "branch", "split"):
                    with self.subTest(narrow=narrow, form=form):
                        source.write_bytes(shrinking_exec_loop_program(narrow, form=form))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_pixel_loops_can_reduce_exec_until_every_quad_is_done(self):
        from tools.check_direct_raster import shrinking_exec_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for limit in (0, 1, 3, 7):
                    with self.subTest(narrow=narrow, limit=limit):
                        source.write_bytes(shrinking_exec_loop_program(narrow, limit))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"escape": True}, {"widen": True}):
                source.write_bytes(shrinking_exec_loop_program(**options))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_a_selected_mask_has_no_bits_outside_its_parent(self):
        from tools.check_direct_raster import mask_difference_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for empty in (False, True):
                    for unrelated in (False, True):
                        if empty and unrelated:
                            continue
                        with self.subTest(narrow=narrow, empty=empty, unrelated=unrelated):
                            source.write_bytes(mask_difference_program(narrow, empty, unrelated))
                            result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                    capture_output=True, text=True)
                            self.assertEqual(result.returncode, 65 if unrelated else 0, result.stderr)

    def test_scalar_counter_after_a_pixel_selection_without_execz(self):
        from tools.check_direct_raster import unskipped_counter_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for empty, unbound in ((False, False), (True, False), (False, True)):
                    with self.subTest(narrow=narrow, empty=empty, unbound=unbound):
                        source.write_bytes(unskipped_counter_program(narrow, empty, unbound))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if unbound else 0, result.stderr)

    def test_scalar_counted_loops_inside_an_execz_guard(self):
        from tools.check_direct_raster import selected_counted_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for empty in (False, True):
                    for rounds in (0, 1, 3):
                        with self.subTest(narrow=narrow, empty=empty, rounds=rounds):
                            source.write_bytes(selected_counted_loop_program(rounds, narrow, empty))
                            result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                    capture_output=True, text=True)
                            self.assertEqual(result.returncode, 0, result.stderr)
            source.write_bytes(selected_counted_loop_program(escape=True))
            result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)

    def test_pixel_texture_min_requires_covered_defined_nonreturning_inputs(self):
        from tools.check_direct_raster import texture_min_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for mode in ("full", "mask", "empty", "bounded", "primitive", "quad"):
                    with self.subTest(narrow=narrow, mode=mode):
                        source.write_bytes(texture_min_program(mode, wave32=narrow))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if mode == "quad" else 0, result.stderr)
            for options in ({"returning": True}, {"undefined": True}, {"mode": "primitive", "unknown_primitive": True}):
                source.write_bytes(texture_min_program(**options))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_mask_changes_join_before_the_ancestor_restore(self):
        from tools.check_direct_raster import forward_mask_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for expand in (False, True):
                    with self.subTest(narrow=narrow, expand=expand):
                        source.write_bytes(forward_mask_program(narrow, restore_local=False, expand=expand))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_execz_can_guard_an_existing_selection(self):
        from tools.check_direct_raster import shared_restore_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for widen in (False, True):
                    with self.subTest(narrow=narrow, widen=widen):
                        source.write_bytes(shared_restore_program(narrow, skipped=False, widen=widen, late_skip=True))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if widen else 0, result.stderr)

    def test_uniform_branch_can_join_at_the_exec_restore(self):
        from tools.check_direct_raster import guarded_branch_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for taken in (False, True):
                source.write_bytes(guarded_branch_program(taken, common_restore=True))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_nested_saveexec_can_share_its_ancestor_restore(self):
        from tools.check_direct_raster import shared_restore_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for skipped in (False, True):
                    for widen in (False, True):
                        with self.subTest(narrow=narrow, skipped=skipped, widen=widen):
                            source.write_bytes(shared_restore_program(narrow, skipped=skipped, widen=widen))
                            result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                    capture_output=True, text=True)
                            self.assertEqual(result.returncode, 65 if skipped and widen else 0, result.stderr)

    def test_uniform_data_flow_through_ported_numeric_operations(self):
        from tools.check_direct_raster import uniform_chain_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for varying in (False, True):
                    with self.subTest(narrow=narrow, varying=varying):
                        source.write_bytes(uniform_chain_program(narrow, varying=varying))
                        output = Path(work) / (str(narrow) + str(varying) + ".dxil")
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if varying else 0, result.stderr)

    def test_uniform_value_survives_a_strict_subset_of_its_mask(self):
        from tools.check_direct_raster import uniform_chain_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                source.write_bytes(uniform_chain_program(narrow, nested=True))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_forward_mask_flow_keeps_exec_inside_the_guard(self):
        from tools.check_direct_raster import forward_mask_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for shape in ("bounded", "empty", "widen", "scalar_escape"):
                    with self.subTest(narrow=narrow, shape=shape):
                        source.write_bytes(forward_mask_program(narrow, shape == "empty", shape == "widen",
                                                                shape == "scalar_escape"))
                        output = Path(work) / (str(narrow) + shape + ".dxil")
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if shape in ("widen", "scalar_escape") else 0, result.stderr)

    def test_dxil_only_compute_cli(self):
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        with TemporaryDirectory() as work:
            folder = Path(work)
            source = folder / "input.dxbc"
            source.write_bytes(uav_shader([0x7e0002ff, 0x12345678, 0xbf810000]))
            output = folder / "compute.dxil"
            profile = folder / "profile"
            subprocess.run([compiler, source, "--dxil-out", output, "--profile-out", profile], check=True)
            data = output.read_bytes()
            self.assertEqual(data[:4], b"DXBC")
            count, = struct.unpack_from("<I", data, 28)
            chunks = struct.unpack_from(f"<{count}I", data, 32)
            dxil = next(at for at in chunks if data[at:at + 4] == b"DXIL")
            model, = struct.unpack_from("<I", data, dxil + 8)
            self.assertEqual(model >> 16, 5)
            self.assertEqual(profile.read_text(), f"cs_{(model >> 4) & 15}_{model & 15}")
            self.assertEqual({p.name for p in folder.iterdir()}, {"input.dxbc", "compute.dxil", "profile"})

            # The literal word of the last instruction is missing.
            source.write_bytes(uav_shader([0x7e0002ff]))
            invalid = folder / "invalid.dxil"
            refused = subprocess.run([compiler, source, "--dxil-out", invalid], capture_output=True, text=True)
            self.assertEqual(refused.returncode, 1, refused.stderr)
            self.assertIn("truncated shader instruction", refused.stderr)
            self.assertFalse(invalid.exists())

            # A compute container relabelled as a pixel shader has no output signature.
            pixel = bytearray(uav_shader([0xbf810000]))
            first, second = struct.unpack_from("<II", pixel, 32)
            struct.pack_into("<I", pixel, first + 8, 0x60)
            pixel[second + 8 + 4 + 24] = 0
            source.write_bytes(pixel)
            unsupported = subprocess.run([compiler, source, "--dxil-out", invalid], capture_output=True, text=True)
            self.assertEqual(unsupported.returncode, 65, unsupported.stderr)
            self.assertIn("missing raster output signature", unsupported.stderr)
            self.assertFalse(invalid.exists())


class DirectRaster(unittest.TestCase):
    def test_selected_half_to_float_with_output_scaling(self):
        from tools.check_direct_raster import program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "scaled.dxbc"
            cases = [(0x600 | select << 16 | scale << 14, True) for select in (4, 5) for scale in (1, 2, 3)]
            # A byte-select, clamp, source negation or partial destination has different semantics.
            cases.extend((control, False) for control in (0x04600, 0x46600, 0x144600, 0x44400))
            for control, supported in cases:
                with self.subTest(control=hex(control)):
                    code = (0x7e0002ff, 0x38003c00, 0x7e0216f9, control, 0xf8001801, 1, 0xbf810000)
                    source.write_bytes(program(0, code, [], [("SV_Target", 0, 64, 3, 0, 1, 14)]))
                    result = subprocess.run([compiler, source, "--dxil-out", source.with_suffix(".dxil")],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0 if supported else 65, result.stderr)
                    if not supported:
                        self.assertIn("v_cvt_f32_f16", result.stderr)

    def test_conservative_depth_uses_mrtz_x_and_preserves_the_semantic(self):
        from tools.check_direct_raster import program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        code = (0x7e0002ff, 0x3e000000, 0xf8001881, 0, 0xbf810000)
        with TemporaryDirectory() as work:
            source = Path(work) / "depth.dxbc"
            dest = source.with_suffix(".dxil")
            for semantic, system in (("SV_DepthLessEqual", 68), ("SV_DepthGreaterEqual", 67)):
                output = (semantic, 0, system, 3, 0xffffffff, 1, 14)
                with self.subTest(semantic=semantic):
                    source.write_bytes(program(0, code, [], [output]))
                    result = subprocess.run([compiler, source, "--dxil-out", dest], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(semantic.encode() + b"\0", dest.read_bytes())
                    source.write_bytes(program(0, code, [], [output, ("SV_Depth", 0, 65, 3, 0xffffffff, 1, 14)]))
                    result = subprocess.run([compiler, source, "--dxil-out", dest], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)

    def test_conservative_depth_requires_the_guest_position_mode(self):
        from tools.check_direct_raster import conservative_position_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "position.dxbc"
            dest = source.with_suffix(".dxil")
            for mode, register in ((5, 0), (4, 0), (7, 0), (5, 1)):
                with self.subTest(mode=mode, register=register):
                    source.write_bytes(conservative_position_program(mode, register))
                    result = subprocess.run([compiler, source, "--dxil-out", dest], capture_output=True, text=True)
                    if (mode, register) == (5, 0):
                        self.assertEqual(result.returncode, 0, result.stderr)
                    else:
                        self.assertEqual(result.returncode, 65, result.stderr)
                        self.assertIn("centroid position", result.stderr)

    def test_uniform_quad_exchange_controls_wave_branch(self):
        from tools.check_direct_raster import quad_sum_branch_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for helpers in (False, True):
                    with self.subTest(narrow=narrow, helpers=helpers):
                        source.write_bytes(quad_sum_branch_program(narrow, helpers))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if helpers else 0, result.stderr)
                        if helpers:
                            self.assertIn("VCC branch needs a uniform mask", result.stderr)

    def test_nested_numeric_arm_can_have_a_guarded_complement(self):
        from tools.check_direct_raster import unskipped_nested_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for empty in (False, True):
                    for crossing in (False, True):
                        with self.subTest(narrow=narrow, empty=empty, crossing=crossing):
                            source.write_bytes(unskipped_nested_program(narrow, empty, skip_else=True, crossing=crossing))
                            output = Path(work) / f"{narrow}-{empty}-{crossing}.dxil"
                            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                            self.assertEqual(result.returncode, 65 if crossing else 0, result.stderr)
                            self.assertEqual(output.exists(), not crossing)

    def test_guarded_uniform_select_can_feed_readfirstlane(self):
        from tools.check_direct_raster import combined_vcc_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            for narrow in (False, True):
                for varying in (False, True):
                    for sgpr in (False, True):
                        with self.subTest(narrow=narrow, varying=varying, sgpr=sgpr):
                            source = Path(work) / "pixel.dxbc"
                            source.write_bytes(combined_vcc_program(wave32=narrow, varying=varying, firstlane=True,
                                                                   sgpr_select=sgpr))
                            output = Path(work) / f"{narrow}-{varying}-{sgpr}.dxil"
                            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                            self.assertEqual(result.returncode, 65 if varying else 0, result.stderr)
                            self.assertEqual(output.exists(), not varying)

    def test_terminal_null_export_allows_scheduling_waits(self):
        from tools.check_direct_raster import survivor_execz_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            source.write_bytes(survivor_execz_program(terminal_wait=True))
            result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_acyclic_backward_edges_are_not_treated_as_loops(self):
        from tools.check_direct_raster import backward_diamond_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for conditional in (False, True):
                for looped in (False, True):
                    with self.subTest(conditional=conditional, looped=looped):
                        source.write_bytes(backward_diamond_program(conditional, looped))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_parent_vector_definitions_survive_a_subset_mask_restore(self):
        from tools.check_direct_raster import subset_restore_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for widen in (False, True):
                    with self.subTest(narrow=narrow, widen=widen):
                        source.write_bytes(subset_restore_program(narrow, widen))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if widen else 0, result.stderr)

    def test_scalar_loops_preserve_proven_entry_exec_and_relative_predicates(self):
        from tools.check_direct_raster import PARENT_PREDICATES, parent_predicate_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for name, narrow, parent, child in PARENT_PREDICATES:
                for rounds in (1,3):
                    with self.subTest(name=name, rounds=rounds):
                        source.write_bytes(parent_predicate_program(narrow, parent, child, looped=True, rounds=rounds))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
            for narrow in (False,True):
                source.write_bytes(parent_predicate_program(narrow, looped=True, clobber_alias=True))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_uniform_branches_join_known_saved_masks_and_vcc_predicates(self):
        from tools.check_direct_raster import JOINED_MASKS, joined_mask_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for name, narrow, vcc in JOINED_MASKS:
                with self.subTest(name=name):
                    source.write_bytes(joined_mask_program(narrow, vcc))
                    result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                source.write_bytes(joined_mask_program(narrow, vcc, bad_arm=True))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)
            for narrow in (False, True):
                source.write_bytes(joined_mask_program(narrow, vcc=True, bad_arm=True, predicate_use=True))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_pixel_typed_buffer_reads_require_a_typed_view_and_element_index(self):
        from tools.check_direct_raster import TYPED_BUFFER_READS, typed_buffer_read_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for name, channels, narrow, mode, uav in TYPED_BUFFER_READS:
                with self.subTest(name=name):
                    source.write_bytes(typed_buffer_read_program(channels, narrow, mode, uav))
                    result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"structured": True}, {"bad_address": True}, {"mode": "zero", "structured": True}, {"mode": "zero", "bad_address": True}):
                source.write_bytes(typed_buffer_read_program(**options))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_texture_extrema_validate_volume_coordinates_and_atomic_flags(self):
        from tools.check_direct_raster import TEXTURE_EXTREMA, texture_min_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for name, op, dim, narrow, mode, nsa in TEXTURE_EXTREMA:
                with self.subTest(name=name):
                    source.write_bytes(texture_min_program(mode, wave32=narrow, op=op, dim=dim, nsa=nsa, negative=True))
                    result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"returning": True}, {"undefined": True}, {"mode": "quad"}):
                source.write_bytes(texture_min_program(dim=2, op="umax", **options))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_uniform_predicates_can_be_restricted_to_a_child_exec(self):
        from tools.check_direct_raster import PARENT_PREDICATES, parent_predicate_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for name, narrow, parent, child in PARENT_PREDICATES:
                with self.subTest(name=name):
                    source.write_bytes(parent_predicate_program(narrow, parent, child))
                    result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for narrow in (False, True):
                source.write_bytes(parent_predicate_program(narrow, escape=True))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_nested_vcc_loops_keep_invariant_vector_broadcasts_after_sealing(self):
        from tools.check_direct_raster import nested_vcc_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for guarded in (False, True):
                for varying in (False, True):
                    with self.subTest(guarded=guarded, varying=varying):
                        source.write_bytes(nested_vcc_loop_program(guarded, varying))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if varying else 0, result.stderr)

    def test_heap_texture_dimension_queries_validate_the_complete_descriptor(self):
        from tools.check_direct_raster import HEAP_RESOURCE_INFOS, resource_info_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for name, dim, mask, mip, narrow, mode in HEAP_RESOURCE_INFOS:
                with self.subTest(name=name):
                    source.write_bytes(resource_info_program(dim, mask, mip, narrow, mode, heap=True))
                    result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"short_descriptor": True}, {"clobber_descriptor": True}):
                source.write_bytes(resource_info_program(heap=True, **options))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_texture_dimension_queries_pack_only_requested_fields(self):
        from tools.check_direct_raster import RESOURCE_INFOS, resource_info_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for name, dim, mask, mip, narrow, mode in RESOURCE_INFOS:
                with self.subTest(name=name):
                    source.write_bytes(resource_info_program(dim, mask, mip, narrow, mode))
                    result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"mask": 4}, {"undefined": True}):
                source.write_bytes(resource_info_program(**options))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_loop_invariant_table_high_words_remain_known_constants(self):
        from tools.check_direct_raster import descriptor_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for clobber in (False, True):
                    with self.subTest(narrow=narrow, clobber=clobber):
                        source.write_bytes(descriptor_loop_program(narrow, clobber))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if clobber else 0, result.stderr)

    def test_numeric_vcc_words_have_a_distinct_lifetime_from_lane_predicates(self):
        from tools.check_direct_raster import scalar_vcc_scratch_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for high in (False, True):
                    for after in (False, True):
                        with self.subTest(narrow=narrow, high=high, after=after):
                            source.write_bytes(scalar_vcc_scratch_program(narrow, high, after))
                            result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                    capture_output=True, text=True)
                            expected = 65 if after and (not narrow or not high) else 0
                            self.assertEqual(result.returncode, expected, result.stderr)
                source.write_bytes(scalar_vcc_scratch_program(narrow, predicate=True))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_uniform_vcc_loops_can_load_and_sample_resources(self):
        from tools.check_direct_raster import counted_resource_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for kind in ("cbv", "lz", "l", "d", "implicit", "mix", "survivor_lz"):
                with self.subTest(kind=kind):
                    source.write_bytes(counted_resource_loop_program(kind, vcc=True))
                    result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            source.write_bytes(counted_resource_loop_program(vcc=True, varying=True))
            result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)

    def test_typed_buffer_extrema_preserve_unsigned_and_signed_comparisons(self):
        from tools.check_direct_raster import TYPED_EXTREMA, buffer_extremum_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for name, op, narrow, mode in TYPED_EXTREMA:
                with self.subTest(name=name):
                    source.write_bytes(buffer_extremum_program(op, narrow, mode, typed=True))
                    result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_buffer_extrema_need_covered_nonreturning_defined_operands(self):
        from tools.check_direct_raster import BUFFER_EXTREMA, buffer_extremum_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for name, op, narrow, mode in BUFFER_EXTREMA:
                with self.subTest(name=name):
                    source.write_bytes(buffer_extremum_program(op, narrow, mode))
                    result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"returning": True}, {"mode": "quad"}):
                source.write_bytes(buffer_extremum_program(**options))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_unskipped_selection_can_discard_its_complement(self):
        from tools.check_direct_raster import complement_kill_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for empty in (False, True):
                    with self.subTest(narrow=narrow, empty=empty):
                        source.write_bytes(complement_kill_program(narrow, empty))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_selected_arm_can_join_before_a_narrower_restore(self):
        from tools.check_direct_raster import aliased_saveexec_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for empty in (False, True):
                    with self.subTest(narrow=narrow, empty=empty):
                        source.write_bytes(aliased_saveexec_program(narrow, empty, intersection=True))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_saveexec_can_restore_an_unclobbered_alias_of_its_entry(self):
        from tools.check_direct_raster import aliased_saveexec_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for narrow in (False, True):
                for empty in (False, True):
                    with self.subTest(narrow=narrow, empty=empty):
                        source.write_bytes(aliased_saveexec_program(narrow, empty))
                        result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                source.write_bytes(aliased_saveexec_program(narrow, clobber=True))
                result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "pixel.dxil"],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_guarded_uniform_mask_combinations_keep_their_exec_domain(self):
        from tools.check_direct_raster import combined_vcc_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for op in ("and", "or", "xor", "andn", "select", "notor"):
                for first in (False, True):
                    for second in (False, True):
                        for narrow in (False, True):
                            with self.subTest(op=op, first=first, second=second, narrow=narrow):
                                source.write_bytes(combined_vcc_program(first, second, op, narrow))
                                output = Path(work) / f"{op}-{first}-{second}-{narrow}.dxil"
                                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                                self.assertEqual(result.returncode, 0, result.stderr)
                                self.assertTrue(output.exists())
                for invalid in ("varying", "escape"):
                    with self.subTest(op=op, invalid=invalid):
                        source.write_bytes(combined_vcc_program(op=op, **{invalid: True}))
                        output = Path(work) / f"{op}-{invalid}.dxil"
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65, result.stderr)
                        self.assertFalse(output.exists())

    def test_guarded_quad_broadcasts_keep_inactive_sources_zero(self):
        from tools.check_direct_raster import GUARDED_QUADS, guarded_quad_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "pixel.dxbc"
            for name, lane, narrow, empty in GUARDED_QUADS:
                with self.subTest(name=name):
                    source.write_bytes(guarded_quad_program(lane, narrow, empty))
                    output = Path(work) / (name + ".dxil")
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(output.exists())
            source.write_bytes(guarded_quad_program(pattern=0x801b))
            output = Path(work) / "invalid.dxil"
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertFalse(output.exists())

    def test_vertex_cmpx_preserves_only_unwritten_vcc(self):
        from tools.check_direct_raster import flat_heap_texel_vertex_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            for clobber in (False, True):
                with self.subTest(clobber=clobber):
                    source = Path(work) / "vertex.dxbc"
                    source.write_bytes(flat_heap_texel_vertex_program(clobber))
                    output = Path(work) / f"{clobber}.dxil"
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65 if clobber else 0, result.stderr)
                    self.assertEqual(output.exists(), not clobber)

    def test_vertex_narrowing_regions_share_only_the_enclosing_restore(self):
        from tools.check_direct_raster import shared_heap_texel_vertex_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "vertex.dxbc"
            source.write_bytes(shared_heap_texel_vertex_program())
            result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "vertex.dxil"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            for name in ("early_restore", "clobber"):
                with self.subTest(name=name):
                    source.write_bytes(shared_heap_texel_vertex_program(**{name: True}))
                    output = Path(work) / (name + ".dxil")
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertFalse(output.exists())

    def test_vertex_readonly_regions_preserve_mask_and_scalar_lifetimes(self):
        from tools.check_direct_raster import guarded_heap_texel_vertex_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "vertex.dxbc"
            for nested in (False, True):
                for deferred in (False, True):
                    with self.subTest(nested=nested, deferred=deferred):
                        source.write_bytes(guarded_heap_texel_vertex_program(nested, deferred))
                        output = Path(work) / f"{nested}-{deferred}.dxil"
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertTrue(output.exists())
            for name, options in (("mask", dict(invalid_mask=True)), ("scalar", dict(escape_scalar=True))):
                with self.subTest(name=name):
                    source.write_bytes(guarded_heap_texel_vertex_program(**options))
                    output = Path(work) / (name + ".dxil")
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertFalse(output.exists())

    def test_vertex_heap_texture_loads_require_a_complete_descriptor(self):
        from tools.check_direct_raster import heap_texel_vertex_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "vertex.dxbc"
            for mip in (False, True):
                for sparse in (False, True):
                    with self.subTest(mip=mip, sparse=sparse):
                        source.write_bytes(heap_texel_vertex_program(mip, sparse))
                        output = Path(work) / f"{mip}-{sparse}.dxil"
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertTrue(output.exists())
            for name, options in (("short", dict(short_descriptor=True)),
                                  ("clobbered", dict(clobber=True)), ("packed", dict(packed=True))):
                with self.subTest(name=name):
                    source.write_bytes(heap_texel_vertex_program(**options))
                    output = Path(work) / (name + ".dxil")
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertFalse(output.exists())

    def test_vertex_and_pixel_comparison_matches_standalone(self):
        from tools.check_direct_raster import programs

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        with TemporaryDirectory() as work:
            for packed in (False, True):
                folder = Path(work) / str(packed)
                folder.mkdir()
                for name, program in programs(packed).items():
                    with self.subTest(packed=packed, name=name):
                        source = folder / (name + ".dxbc")
                        direct = folder / (name + ".dxil")
                        sidecar = folder / (name + ".comparison")
                        profile = folder / (name + ".profile")
                        source.write_bytes(program)
                        subprocess.run([compiler, source, "--dxil-out", direct, "--profile-out", profile], check=True)
                        vertex = name.endswith("vertex") or name.startswith("heap_texel_vertex")
                        stage = "vs" if vertex else "gs" if name.endswith("geometry") else "ps"
                        self.assertEqual(profile.read_text(), stage + "_6_6")
                        comparison = subprocess.run([compiler, source, "--hlsl-out", folder / (name + ".hlsl"),
                                                     "--dxil-out", sidecar], capture_output=True, text=True)
                        if comparison.returncode and (name in ("kill_quad", "kill_all", "same_vcc_arm")
                                                      or name.startswith(("quad_sum_branch_", "quad_sign_", "scheduled_kill_"))):
                            # The source backend refuses these conditional quad exchanges.
                            self.assertEqual(comparison.returncode, 65)
                            self.assertIn("quad exchange behind", comparison.stderr)
                            continue
                        self.assertEqual(comparison.returncode, 0, comparison.stderr)
                        self.assertEqual(direct.read_bytes(), sidecar.read_bytes())

    def test_merged_vertex_requires_its_own_lane_record_and_next_stage(self):
        from tools.check_direct_raster import merged_vertex_code, program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        inputs = [("POSITION", 0, 0, 3, 0, 3, 3), ("TEXCOORD", 1, 0, 3, 1, 3, 3)]
        outputs = [("SV_Position", 0, 1, 3, 0, 15, 0), ("TEXCOORD", 0, 0, 3, 1, 3, 0)]
        cases = [(0x8f068b06, 0x8f068a06),  # wave base uses a different record size
                 (0x00194102, 0x00192102),  # lane stride disagrees with the interface
                 (0xd9340010, 0xd9360010),  # global data share
                 (0xd9340010, 0xd9340020),  # writes into the following vertex
                 (0x00000d0f, 0x00000f0f),  # address exported as varying data
                 (0xbe802018, 0xbe80201a),  # jumps to an unknown address
                 (0xbe802018, 0xbf810000)]  # omits the handoff
        with TemporaryDirectory() as work:
            for word, replacement in cases:
                with self.subTest(replacement=replacement):
                    code = merged_vertex_code()
                    code[code.index(word)] = replacement
                    source = Path(work) / "vertex.dxbc"
                    output = Path(work) / "vertex.dxil"
                    source.write_bytes(program(1, code, inputs, outputs))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertFalse(output.exists())

    def test_predicated_sample_rejects_escaping_scalar_and_clobbered_mask(self):
        from examples.lanes.raster_fixture import SAMPLER_PIXEL_RESOURCES, SAMPLER_PIXEL_USED, SAMPLER_PIXEL_USER
        from tools.check_direct_raster import masked_sample_code, program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        cases = [
            (0xbf8c3f70, 0x7e0e0214),  # export s20, set only in a taken sampling arm
            (0xf40c0100, 0xf40c0200),  # the eight-word descriptor now covers the saved mask
            (0xbf88000a, 0xbf880008),  # skip the descriptor setup but still execute the sample
        ]
        with TemporaryDirectory() as work:
            for before, after in cases:
                with self.subTest(before=hex(before)):
                    code = masked_sample_code(1)
                    code[code.index(before)] = after
                    source = Path(work) / "pixel.dxbc"
                    output = Path(work) / "pixel.dxil"
                    source.write_bytes(program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                                               [("SV_Target", 0, 64, 1, 0, 1, 0)], enabled=0x102,
                                               user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED,
                                               bindings=SAMPLER_PIXEL_RESOURCES))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertFalse(output.exists())

    def test_conditional_texture_masks_cannot_escape_to_unselected_quads(self):
        from examples.lanes.raster_fixture import SAMPLER_PIXEL_RESOURCES, SAMPLER_PIXEL_USED, SAMPLER_PIXEL_USER
        from tools.check_direct_raster import masked_compare_code, program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        with TemporaryDirectory() as work:
            for words in ((0xd5010007, 0x00112e8b),  # explicit SGPR mask written inside the arm
                          (0xd5010007, 0x01a92e8b)):  # VCC written inside the arm
                with self.subTest(words=words):
                    source, output = Path(work) / "input.dxbc", Path(work) / "out.dxil"
                    code = masked_compare_code(1, after_restore=words)
                    source.write_bytes(program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                                               [("SV_Target", 0, 64, 1, 0, 1, 0)], enabled=0x102,
                                               user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED,
                                               bindings=SAMPLER_PIXEL_RESOURCES))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertFalse(output.exists())

    def test_nested_exec_edges_preserve_lane_and_scalar_definitions(self):
        from tools.check_direct_raster import program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # s10 saves original coverage. s12 saves the outer selected mask.
        start = (0x7e060f02, 0x36060683, 0x7e08028a, 0xbe8a047e, 0x7daa0680)
        cases = [
            # A wave skipping the inner block must not have lanes reactivated
            # from the older saved mask inside it.
            (0xbe8c047e, 0x7daa0681, 0xbf880002, 0x8afe7e0c, 0x7e080294),
            # Only the narrowed lanes initialized v7. The complement reads v7.
            (0x7d840681, 0xbe8c246a, 0x7e0e0294, 0x8afe7e0c, 0x7e080307),
        ]
        with TemporaryDirectory() as temp:
            source, out = Path(temp) / "input.dxbc", Path(temp) / "out.dxil"
            for body in cases:
                code = (*start, 0xbf880000 | len(body), *body, 0xbefe040a, 0xf800180f, 0x04040404, 0xbf810000)
                source.write_bytes(program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                                           [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102))
                result = subprocess.run([compiler, source, "--dxil-out", out], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)
                self.assertFalse(out.exists())

    def test_only_an_empty_mask_can_ignore_an_uninitialized_move(self):
        from tools.check_direct_raster import survivor_execz_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # Restore survivors before the v99 read. The move now has active lanes.
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            source.write_bytes(survivor_execz_program(empty=False))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertIn("unbound raster operand Vgpr(99)", result.stderr)

    def test_pixel_scalar_counted_loops_preserve_their_entry_state(self):
        from tools.check_direct_raster import COUNTED_LOOPS, counted_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            for name, rounds, scc1, full, explicit in COUNTED_LOOPS:
                with self.subTest(name=name):
                    source = Path(work) / "input.dxbc"
                    output = Path(work) / (name + ".dxil")
                    source.write_bytes(counted_loop_program(rounds, scc1, full, explicit_exec=explicit))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(output.exists())
            source.write_bytes(counted_loop_program(clobber_mask=True))
            result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "bad.dxil"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertFalse((Path(work) / "bad.dxil").exists())

    def test_pixel_typed_stores_require_covered_lanes_and_all_four_words(self):
        from tools.check_direct_raster import TYPED_BUFFER_STORES, typed_buffer_store_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source, output = Path(work) / "input.dxbc", Path(work) / "out.dxil"
            cases = [(dict(wave32=narrow, mode=mode), 0) for _, narrow, mode in TYPED_BUFFER_STORES]
            cases.extend((options, 65) for options in ({"missing": True}, {"widen": True}, {"srv": True}))
            for options, status in cases:
                with self.subTest(options=options):
                    source.write_bytes(typed_buffer_store_program(**options))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, status, result.stderr)

    def test_raster_integer_operations_check_their_consumed_words(self):
        from tools.check_direct_raster import vector_limits_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source, output = Path(work) / "input.dxbc", Path(work) / "out.dxil"
            for op in ("max", "mulhi", "median"):
                for missing in (False, True):
                    with self.subTest(op=op, missing=missing):
                        source.write_bytes(vector_limits_program(op, missing))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if missing and op == "median" else 0, result.stderr)

    def test_rotated_vector_copy_runs_only_on_the_back_edge(self):
        from tools.check_direct_raster import rotated_copy_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source, output = Path(work) / "input.dxbc", Path(work) / "out.dxil"
            for narrow in (False, True):
                for rounds, varying in ((1, False), (3, False), (3, True)):
                    with self.subTest(narrow=narrow, rounds=rounds, varying=varying):
                        source.write_bytes(rotated_copy_loop_program(narrow, rounds, varying))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if varying else 0, result.stderr)

    def test_remaining_mask_guards_only_proven_nonempty_loop_comparisons(self):
        from tools.check_direct_raster import rotated_predicate_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source, output = Path(work) / "input.dxbc", Path(work) / "out.dxil"
            for narrow in (False, True):
                for condition, narrow_again in ((False, False), (True, False), (True, True)):
                    with self.subTest(narrow=narrow, condition=condition, narrow_again=narrow_again):
                        source.write_bytes(rotated_predicate_loop_program(narrow, driver_condition=condition,
                                                                         narrow_again=narrow_again))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if narrow_again else 0, result.stderr)

    def test_loop_complement_preserves_its_incoming_broadcast(self):
        from tools.check_direct_raster import loop_complement_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source, output = Path(work) / "input.dxbc", Path(work) / "out.dxil"
            for narrow in (False, True):
                for varying in (False, True):
                    with self.subTest(narrow=narrow, varying=varying):
                        source.write_bytes(loop_complement_program(narrow, varying))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if varying else 0, result.stderr)

    def test_loop_header_preserves_predicate_type(self):
        from tools.check_direct_raster import predicate_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source, output = Path(work) / "input.dxbc", Path(work) / "out.dxil"
            for narrow in (False, True):
                for update, clobber in ((False, False), (True, False), (True, True)):
                    with self.subTest(narrow=narrow, update=update, clobber=clobber):
                        source.write_bytes(predicate_loop_program(narrow, update, clobber))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if clobber else 0, result.stderr)

    def test_pixel_scalar_loops_load_and_sample_with_stable_bindings(self):
        from tools.check_direct_raster import COUNTED_RESOURCE_LOOPS, counted_resource_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "input.dxbc"
            for name, kind, full, explicit in COUNTED_RESOURCE_LOOPS:
                with self.subTest(name=name):
                    source.write_bytes(counted_resource_loop_program(kind, full, explicit_exec=explicit))
                    output = Path(work) / (name + ".dxil")
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(output.exists())
            for name, data in (
                ("descriptor", counted_resource_loop_program(clobber_descriptor=True)),
                ("implicit_coverage", counted_resource_loop_program("implicit", False)),
            ):
                with self.subTest(name=name):
                    source.write_bytes(data)
                    output = Path(work) / (name + ".dxil")
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertFalse(output.exists())

    def test_nested_predication_accepts_scalar_selected_lane_masks(self):
        from tools.check_direct_raster import MASK_SELECTIONS, selected_mask_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "input.dxbc"
            for name, condition, invert, narrow, empty in MASK_SELECTIONS:
                with self.subTest(name=name):
                    source.write_bytes(selected_mask_program(condition, invert, narrow, empty))
                    output = Path(work) / (name + ".dxil")
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(output.exists())
            source.write_bytes(selected_mask_program(condition=None))
            output = Path(work) / "undefined-condition.dxil"
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertFalse(output.exists())

    def test_nested_sampling_accepts_heap_samplers_and_explicit_lod(self):
        from tools.check_direct_raster import nested_sample_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "input.dxbc"
            for name, options in (
                ("heap", dict(heap_sampler=True)),
                ("heap_inside", dict(heap_sampler=True, sampler_inside=True)),
                ("heap_gradient", dict(heap_sampler=True, gradients=True)),
                ("lod", dict(lod=True)),
            ):
                with self.subTest(name=name):
                    source.write_bytes(nested_sample_program(**options))
                    output = Path(work) / (name + ".dxil")
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(output.exists())

    def test_unskipped_inner_masks_reconverge_inside_the_outer_arm(self):
        from tools.check_direct_raster import unskipped_nested_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "input.dxbc"
            for narrow in (False, True):
                for empty in (False, True):
                    with self.subTest(narrow=narrow, empty=empty):
                        source.write_bytes(unskipped_nested_program(narrow, empty))
                        output = Path(work) / f"{narrow}-{empty}.dxil"
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertTrue(output.exists())
                source.write_bytes(unskipped_nested_program(narrow, escape=True))
                output = Path(work) / f"escape-{narrow}.dxil"
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)
                self.assertFalse(output.exists())

    def test_guarded_vcc_requires_uniform_inputs_and_its_own_exec_guard(self):
        from tools.check_direct_raster import GUARDED_VCCS, guarded_vcc_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "input.dxbc"
            for name, taken, narrow, empty in GUARDED_VCCS:
                with self.subTest(name=name):
                    source.write_bytes(guarded_vcc_program(taken, narrow, empty))
                    output = Path(work) / (name + ".dxil")
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(output.exists())
            for narrow in (False, True):
                for name, options in (("varying", dict(varying=True)), ("escape", dict(escape=True))):
                    with self.subTest(narrow=narrow, name=name):
                        source.write_bytes(guarded_vcc_program(wave32=narrow, **options))
                        output = Path(work) / f"{name}-{narrow}.dxil"
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65, result.stderr)
                        self.assertFalse(output.exists())

    def test_predicated_immediate_scalar_comparison_defines_scc(self):
        from tools.check_direct_raster import guarded_branch_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "input.dxbc"
            for taken in (False, True):
                with self.subTest(taken=taken):
                    source.write_bytes(guarded_branch_program(taken, immediate=True))
                    output = Path(work) / f"{taken}.dxil"
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(output.exists())

    def test_pixel_loop_rejects_varying_induction(self):
        from tools.check_direct_raster import uniform_loop_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            # Start at zero, then add fragment X to the counter each round.
            source.write_bytes(uniform_loop_program(increment=0x4a121306))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertIn("uniform back edge", result.stderr)

    def test_nested_exec_regions_keep_their_own_restore(self):
        from tools.check_direct_raster import nested_guard_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            for save, narrow in ((False, False), (True, False), (False, True), (True, True)):
                for complement in (False, True):
                    for invalid in (False, True):
                        with self.subTest(save=save, narrow=narrow, complement=complement, invalid=invalid):
                            source = Path(work) / "input.dxbc"
                            output = Path(work) / f"{save}-{narrow}-{complement}-{invalid}.dxil"
                            source.write_bytes(nested_guard_program(save, complement, bad_restore=invalid, wave32=narrow))
                            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                            self.assertEqual(result.returncode, 65 if invalid else 0, result.stderr)
                            self.assertEqual(output.exists(), not invalid)

    def test_nested_cmpx_can_share_a_terminal_restore(self):
        from tools.check_direct_raster import nested_guard_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source, output = Path(work) / "input.dxbc", Path(work) / "output.dxil"
            source.write_bytes(nested_guard_program(shared_restore=True))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(output.exists())

    def test_nested_sample_regions_translate_both_mask_forms(self):
        from tools.check_direct_raster import nested_sample_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            for save, shared, gradients in ((False, False, False), (True, False, False), (False, True, False),
                                            (False, False, True), (False, True, True)):
                with self.subTest(save=save, shared=shared, gradients=gradients):
                    source, output = Path(work) / "input.dxbc", Path(work) / f"{save}-{shared}-{gradients}.dxil"
                    source.write_bytes(nested_sample_program(save, shared, gradients))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(output.exists())

    def test_nested_heap_sample_uses_the_same_exec_guards(self):
        from tools.check_direct_raster import nested_sample_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            for deferred in (False, True):
                with self.subTest(deferred=deferred):
                    source, output = Path(work) / "input.dxbc", Path(work) / f"{deferred}.dxil"
                    source.write_bytes(nested_sample_program(heap=True, descriptor_inside=deferred))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(output.exists())

    def test_signed_minimum_and_maximum_use_the_vector_backend(self):
        from tools.check_direct_raster import signed_minmax_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source, output = Path(work) / "input.dxbc", Path(work) / "output.dxil"
            source.write_bytes(signed_minmax_program())
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(output.exists())

    def test_guarded_cube_sample_preserves_the_inactive_lanes(self):
        from tools.check_direct_raster import cube_sample_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source, output = Path(work) / "input.dxbc", Path(work) / "output.dxil"
            source.write_bytes(cube_sample_program(guarded=True))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(output.exists())

    def test_heap_cube_samples_on_both_wave_widths(self):
        from tools.check_direct_raster import cube_sample_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source, output = Path(work) / "input.dxbc", Path(work) / "output.dxil"
            for narrow in (False, True):
                for guarded, lod in ((False, False), (True, False), (False, True)):
                    with self.subTest(narrow=narrow, guarded=guarded, lod=lod):
                        source.write_bytes(cube_sample_program(heap=True, guarded=guarded, wave32=narrow, lod=lod))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_pixel_gradient_sample_reads_the_trailing_clamp(self):
        from tools.check_direct_raster import cube_sample_program, planar_gradient_clamp_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source, output = Path(work) / "input.dxbc", Path(work) / "output.dxil"
            for narrow in (False, True):
                for cube in (False, True):
                    for reg in (9, 63):
                        with self.subTest(narrow=narrow, cube=cube, clamp=reg):
                            shader = (cube_sample_program(heap=True, wave32=narrow, gradient="grad_cl", lod_register=reg)
                                      if cube else planar_gradient_clamp_program(narrow, reg))
                            source.write_bytes(shader)
                            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                            if reg == 63:
                                self.assertNotEqual(result.returncode, 0)
                                self.assertIn("unbound raster operand Vgpr(63)", result.stderr)
                            else:
                                self.assertEqual(result.returncode, 0, result.stderr)
                    if cube:
                        source.write_bytes(cube_sample_program(heap=True, wave32=narrow, gradient="grad"))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_heap_cube_explicit_lod_requires_its_fourth_address(self):
        from tools.check_direct_raster import cube_sample_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            source = Path(work) / "input.dxbc"
            # Redirect just the NSA LOD to an unwritten v63.
            source.write_bytes(cube_sample_program(heap=True, lod=True, lod_register=63))
            result = subprocess.run([compiler, source, "--dxil-out", Path(work) / "output.dxil"],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("unbound raster operand Vgpr(63)", result.stderr)

    def test_guarded_scalar_branch_stays_inside_its_exec_region(self):
        from tools.check_direct_raster import guarded_branch_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as work:
            for name, options, valid in (("live", {}, True), ("skip", {"taken": False}, True),
                                         ("escape", {"escaping": True}, False)):
                with self.subTest(name=name):
                    source, output = Path(work) / "input.dxbc", Path(work) / (name + ".dxil")
                    source.write_bytes(guarded_branch_program(**options))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0 if valid else 65, result.stderr)
                    self.assertEqual(output.exists(), valid)

    def test_guarded_first_lane_checks_its_input_and_output_scope(self):
        from tools.check_direct_raster import guarded_first_lane_program, guarded_scalar_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        cases = [
            (guarded_scalar_program(export_value=(0x7e100200,)), "unbound raster operand Sgpr(0)"),
            (guarded_first_lane_program(source=0x7e120302), "uniform pixel value in v9"),
            (guarded_first_lane_program(export_value=(0x7e100200,)), "unbound raster operand Sgpr(0)"),
        ]
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for code, reason in cases:
                with self.subTest(reason=reason):
                    source.write_bytes(code)
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertIn(reason, result.stderr)

    def test_vertex_complement_cannot_supply_wave_scc(self):
        from tools.check_direct_raster import raw_vertex_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # An always-true comparison sets active bits. Inverting all 64 bits
        # may leave inactive bits set even when every active vertex sees zero.
        ops = (0xd4c20014, 0x00010080, 0x8994c114, 0xbf850001, 0x7e0a02f2)
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "vertex.dxbc", Path(tmp) / "out.dxil"
            source.write_bytes(raw_vertex_program(position_select=ops))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertIn("defined uniform SCC", result.stderr)

    def test_a_bounded_execz_guard_proves_a_nonempty_first_lane_read(self):
        from tools.check_direct_raster import alias_guard_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for mode in ("quad", "odd", "empty"):
                    with self.subTest(narrow=narrow, mode=mode):
                        source.write_bytes(alias_guard_program(narrow, mode, firstlane=True))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_array_depth_comparisons_validate_the_reference_and_layer(self):
        from tools.check_direct_raster import ARRAY_COMPARISONS, array_comparison_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, narrow, mode, nsa in ARRAY_COMPARISONS:
                with self.subTest(name=name):
                    source.write_bytes(array_comparison_program(narrow, mode, nsa))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            source.write_bytes(array_comparison_program(missing_layer=True))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)

    def test_secondary_carry_masks_cannot_escape_a_skipped_quad(self):
        from tools.check_direct_raster import GUARDED_CARRIES, guarded_carry_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, narrow, kind in GUARDED_CARRIES:
                for escape in (False, True):
                    with self.subTest(name=name, escape=escape):
                        source.write_bytes(guarded_carry_program(narrow, kind, escape))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if escape else 0, result.stderr)

    def test_rotated_mask_loops_evaluate_the_entry_test_before_the_body(self):
        from tools.check_direct_raster import rotated_predicate_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for empty in (False, True):
                    for select in (False, True):
                        for scratch in (False, True):
                            with self.subTest(narrow=narrow, empty=empty, select=select, scratch=scratch):
                                source.write_bytes(rotated_predicate_loop_program(narrow, empty, condition_select=select, scratch_mask=scratch))
                                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                                self.assertEqual(result.returncode, 0, result.stderr)
                source.write_bytes(rotated_predicate_loop_program(narrow, scratch_mask=True, covered_inputs=True))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                for options in ({"escape": True}, {"widen": True}, {"fresh": True, "empty": True}, {"clobber": True}):
                    source.write_bytes(rotated_predicate_loop_program(narrow, **options))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)

    def test_guarded_rounding_changes_cannot_escape_to_later_half_operations(self):
        from tools.check_direct_raster import GUARDED_ROUNDING, guarded_rounding_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, narrow, mode in GUARDED_ROUNDING:
                with self.subTest(name=name):
                    source.write_bytes(guarded_rounding_program(narrow, mode))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for narrow in (False, True):
                source.write_bytes(guarded_rounding_program(narrow, escape=True))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_pixel_uint64_texture_atomics_validate_both_data_words(self):
        from tools.check_direct_raster import WIDE_TEXTURE_ATOMICS, texture_min_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, narrow, mode, nsa in WIDE_TEXTURE_ATOMICS:
                with self.subTest(name=name):
                    source.write_bytes(texture_min_program(mode, wave32=narrow, op="umax", wide=True, nsa=nsa))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"missing_high": True}, {"returning": True}, {"dim": 2}):
                source.write_bytes(texture_min_program(op="umax", wide=True, **options))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_covered_arithmetic_preserves_partial_lanes_until_restore(self):
        from tools.check_direct_raster import covered_alu_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for options in ({}, {"kill": True}, {"missing": True}, {"exchange": True}, {"kill": True, "observe": True}):
                    with self.subTest(narrow=narrow, options=options):
                        source.write_bytes(covered_alu_program(narrow, **options))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if any(k in options for k in ("missing", "exchange", "observe")) else 0, result.stderr)

    def test_full_word_proofs_win_over_overlapping_low_half_proofs(self):
        from tools.check_direct_raster import strongest_definition_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                source.write_bytes(strongest_definition_program(narrow))
                for _ in range(12):
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            source.write_bytes(strongest_definition_program(missing_word=True))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)

    def test_nested_lane_regions_do_not_define_untouched_high_halves(self):
        from tools.check_direct_raster import nested_partial_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for options, status in (({}, 0), ({"bad_word": True}, 65), ({"bad_high": True}, 65)):
                    with self.subTest(narrow=narrow, options=options):
                        source.write_bytes(nested_partial_program(narrow, **options))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, status, result.stderr)

    def test_execz_guards_preserve_proven_entry_mask_aliases(self):
        from tools.check_direct_raster import alias_guard_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for mode in ("quad", "odd", "empty"):
                    with self.subTest(narrow=narrow, mode=mode):
                        source.write_bytes(alias_guard_program(narrow, mode))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"borrowed": True}, {"escape": True}, {"clobber": True}):
                source.write_bytes(alias_guard_program(**options))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_joined_mask_phis_retain_each_arms_initialization(self):
        from tools.check_direct_raster import joined_validity_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for half in (False, True):
                    with self.subTest(narrow=narrow, half=half):
                        source.write_bytes(joined_validity_program(narrow, half))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"missing": True}, {"widen": True}):
                source.write_bytes(joined_validity_program(**options))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_mask_snapshots_retain_initialized_low_halves(self):
        from tools.check_direct_raster import partial_mask_restore_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                source.write_bytes(partial_mask_restore_program(narrow))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"missing": True}, {"high": True}, {"full_word": True}):
                source.write_bytes(partial_mask_restore_program(**options))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_pixel_dimensional_texel_loads_use_all_coordinates(self):
        from tools.check_direct_raster import DIMENSIONAL_LOADS, dimensional_load_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, dim, narrow, mode, heap in DIMENSIONAL_LOADS:
                with self.subTest(name=name):
                    source.write_bytes(dimensional_load_program(dim, narrow, mode, heap))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            source.write_bytes(dimensional_load_program(missing=True))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)

    def test_rotated_mask_loops_skip_the_back_edge_restore_on_the_first_trip(self):
        from tools.check_direct_raster import rotated_mask_loop_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow, leading in ((False, False), (False, True), (True, False), (True, True)):
                source.write_bytes(rotated_mask_loop_program(narrow, leading=leading))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"missing_driver": True}, {"scc_read": True}):
                source.write_bytes(rotated_mask_loop_program(**options))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_pixel_sdwa_comparisons_keep_source_selection_and_mask_destinations(self):
        from tools.check_direct_raster import SDWA_COMPARES, sdwa_compare_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, narrow, kind, mode in SDWA_COMPARES:
                with self.subTest(name=name):
                    source.write_bytes(sdwa_compare_program(narrow, kind, mode))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            source.write_bytes(sdwa_compare_program(missing=True))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)

    def test_pixel_carry_outputs_supply_verified_predicate_inputs(self):
        from tools.check_direct_raster import CARRY_CHAINS, carry_chain_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, narrow, sgpr, kind, bias, mode in CARRY_CHAINS:
                with self.subTest(name=name):
                    source.write_bytes(carry_chain_program(narrow, sgpr, kind, bias, mode))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"sgpr": True, "missing": True}, {"missing": True}, {"sgpr": True, "escape": True}):
                source.write_bytes(carry_chain_program(**options))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)
            for narrow in (False, True):
                source.write_bytes(carry_chain_program(narrow, True, clobber=True))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0 if narrow else 65, result.stderr)

    def test_pixel_pair_shifts_validate_both_input_and_output_words(self):
        from tools.check_direct_raster import PAIR_SHIFTS, pair_shift_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, op, narrow, bias, mode in PAIR_SHIFTS:
                with self.subTest(name=name):
                    source.write_bytes(pair_shift_program(op, narrow, bias, mode))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            source.write_bytes(pair_shift_program(missing=True))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)

    def test_independent_waterfall_lanes_use_their_own_descriptor_group(self):
        from tools.check_direct_raster import LANE_WATERFALLS, lane_waterfall_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, kind, narrow, mode in LANE_WATERFALLS:
                with self.subTest(name=name):
                    source.write_bytes(lane_waterfall_program(kind, narrow, mode))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for narrow in (False, True):
                # Only one incoming branch prepares UVs for a whole quad.
                source.write_bytes(lane_waterfall_program("heapimplicit", narrow, "mixed"))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)
                self.assertIn("first lane needs a uniform pixel value", result.stderr)
            for options in ({"kind": "heapimplicit", "stale_driver": True}, {"kind": "heapimplicit", "changed_coords": True}, {"stale_driver": True}, {"stale_driver": True, "wave32": True}, {"counter": True}, {"counterk": True}, {"vcc_carry": True}, {"escape_read": True}, {"escape": True}, {"cross": True}, {"kind": "sample", "implicit": True}, {"kind": "implicit", "changed_coords": True}, {"kind": "heapimplicit", "mode": "odd", "partial_coords": True}):
                with self.subTest(options=options):
                    source.write_bytes(lane_waterfall_program(**options))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)

    def test_relocation_preserves_private_sampler_site_bindings(self):
        from tools.check_direct_raster import private_sampler_layout_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for looped in (False, True):
                with self.subTest(looped=looped):
                    source.write_bytes(private_sampler_layout_program(looped))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_uniform_waterfalls_execute_one_guest_iteration(self):
        from tools.check_direct_raster import uniform_waterfall_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for scalar in (False, True):
                    for options in ({}, {"varying": True}, {"clobber": True}):
                        with self.subTest(narrow=narrow, scalar=scalar, options=options):
                            source.write_bytes(uniform_waterfall_program(narrow, scalar, **options))
                            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                            self.assertEqual(result.returncode, 65 if options else 0, result.stderr)

    def test_whole_quad_initialization_survives_further_discards(self):
        from tools.check_direct_raster import shrinking_quad_validity_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for fresh in (False, True):
                    with self.subTest(narrow=narrow, fresh=fresh):
                        source.write_bytes(shrinking_quad_validity_program(narrow, fresh))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0 if fresh else 65, result.stderr)

    def test_vector_validity_accumulates_across_masked_writes(self):
        from tools.check_direct_raster import accumulated_validity_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for options in ({}, {"missing": True}, {"partial": True}):
                    with self.subTest(narrow=narrow, options=options):
                        source.write_bytes(accumulated_validity_program(narrow, **options))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if options else 0, result.stderr)

    def test_pixel_predicates_validate_half_and_pair_operands(self):
        from tools.check_direct_raster import NARROW_COMPARES, narrow_compare_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, narrow, kind in NARROW_COMPARES:
                with self.subTest(name=name):
                    source.write_bytes(narrow_compare_program(narrow, kind))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for kind in ("half", "pair"):
                source.write_bytes(narrow_compare_program(kind=kind, bad=True))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_pixel_samples_support_declared_line_and_volume_views(self):
        from tools.check_direct_raster import DIMENSIONAL_SAMPLES, dimensional_sample_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, dim, narrow, mode in DIMENSIONAL_SAMPLES:
                with self.subTest(name=name):
                    source.write_bytes(dimensional_sample_program(dim, narrow, mode))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_half_conversions_preserve_partial_register_initialization(self):
        from tools.check_direct_raster import HALF_CONVERSIONS, half_conversion_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, narrow, mode, value in HALF_CONVERSIONS:
                with self.subTest(name=name):
                    source.write_bytes(half_conversion_program(narrow, mode, value))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for mode in ("bad_full", "bad_high", "bad_move"):
                source.write_bytes(half_conversion_program(mode=mode))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_a_loop_header_cannot_broadcast_a_conditionally_updated_vector(self):
        from tools.check_direct_raster import loop_uniformity_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for selected in (False, True):
                    with self.subTest(narrow=narrow, selected=selected):
                        source.write_bytes(loop_uniformity_program(narrow, selected))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if selected else 0, result.stderr)

    def test_unskipped_cmpx_chains_restore_their_original_mask(self):
        from tools.check_direct_raster import UNSKIPPED_CHAINS, unskipped_chain_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, narrow, mode in UNSKIPPED_CHAINS:
                with self.subTest(name=name):
                    source.write_bytes(unskipped_chain_program(narrow, mode))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for narrow in (False, True):
                source.write_bytes(unskipped_chain_program(narrow, clobber=True))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_terminal_exports_share_one_verified_valid_pixel_mask(self):
        from tools.check_direct_raster import TERMINAL_EXPORTS, terminal_export_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, narrow, mode, targets, expand in TERMINAL_EXPORTS:
                with self.subTest(name=name):
                    source.write_bytes(terminal_export_program(narrow, mode, targets, expand=expand))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            for options in ({"vm": False}, {"targets": 3, "earlier": True}, {"targets": 3, "restore": True}):
                with self.subTest(options=options):
                    source.write_bytes(terminal_export_program(**options))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)

    def test_nested_live_mask_updates_can_rejoin_unselected_quads(self):
        from tools.check_direct_raster import nested_live_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for options in ({}, {"empty": True}, {"escape": True}, {"bad_null": True}):
                    with self.subTest(narrow=narrow, options=options):
                        source.write_bytes(nested_live_program(narrow, **options))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        expected = 65 if options.get("escape") or options.get("bad_null") else 0
                        self.assertEqual(result.returncode, expected, result.stderr)

    def test_shared_exec_backups_survive_bypassed_scalar_writes(self):
        from tools.check_direct_raster import shared_backup_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for options in ({}, {"empty": True}, {"missing": True}):
                    with self.subTest(narrow=narrow, options=options):
                        source.write_bytes(shared_backup_program(narrow, **options))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if options.get("missing") else 0, result.stderr)

    def test_uniform_indexed_buffer_reads_supply_first_lane_values(self):
        from tools.check_direct_raster import UNIFORM_BUFFERS, uniform_buffer_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for cbv in (False, True):
                for name, narrow, mode in UNIFORM_BUFFERS:
                    with self.subTest(name=name, cbv=cbv):
                        source.write_bytes(uniform_buffer_program(narrow, mode, cbv=cbv))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                source.write_bytes(uniform_buffer_program(varying=True, cbv=cbv))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)

    def test_scalar_extrema_keep_unsigned_values_and_scc(self):
        from tools.check_direct_raster import SCALAR_LIMITS, scalar_limits_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, op, limit in SCALAR_LIMITS:
                with self.subTest(name=name):
                    source.write_bytes(scalar_limits_program(op, limit))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_uniform_texture_samples_supply_first_lane_reads(self):
        from tools.check_direct_raster import UNIFORM_SAMPLES, uniform_sample_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for name, narrow, mode, half in UNIFORM_SAMPLES:
                with self.subTest(name=name):
                    source.write_bytes(uniform_sample_program(narrow, mode, half))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            source.write_bytes(uniform_sample_program(varying=True))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)

    def test_selections_can_cross_a_scalar_branch_join(self):
        from tools.check_direct_raster import crossing_nested_program, crossing_selection_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                source.write_bytes(crossing_nested_program(narrow))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                for options in ({}, {"empty": True}, {"undefined": True}):
                    with self.subTest(narrow=narrow, options=options):
                        source.write_bytes(crossing_selection_program(narrow, **options))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if options.get("undefined") else 0, result.stderr)

    def test_scalar_joins_preserve_parent_relative_predicates(self):
        from tools.check_direct_raster import relative_join_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for options in ({}, {"empty": True}, {"varying": True}, {"escape": True}):
                    with self.subTest(narrow=narrow, options=options):
                        source.write_bytes(relative_join_program(narrow, **options))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        expected = 65 if options.get("varying") or options.get("escape") else 0
                        self.assertEqual(result.returncode, expected, result.stderr)

    def test_empty_discard_edge_preserves_scalar_side_effects(self):
        from tools.check_direct_raster import guarded_discard_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for side_effect in (False, True):
                    source.write_bytes(guarded_discard_program(narrow, "shared", side_effect))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65 if side_effect else 0, result.stderr)
                    if side_effect:
                        self.assertIn("unsupported conditional pixel export", result.stderr)

    def test_guarded_discard_restores_coverage_without_wqm(self):
        from tools.check_direct_raster import guarded_coverage_kill_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("requires xshader")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for options in ({}, {"empty": True}, {"twice": True}, {"joining": True}, {"invalid": True}):
                    with self.subTest(narrow=narrow, options=options):
                        source.write_bytes(guarded_coverage_kill_program(narrow, **options))
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65 if options.get("invalid") else 0, result.stderr)

    def test_vcc_arm_requires_equal_live_results(self):
        from tools.check_direct_raster import quad_sign_program, same_first_lane_program, selected_first_lane_program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for narrow in (False, True):
                for data, message in (
                    (selected_first_lane_program(narrow, may_be_empty=True), "first lane needs nonempty"),
                    (same_first_lane_program(narrow, prior=1), "VCC branch"),
                    (same_first_lane_program(narrow, varying=True), "VCC branch"),
                    (quad_sign_program(0, narrow, varying=True), "VCC branch"),
                    (quad_sign_program(1, narrow, keep_denorm_inputs=True), "s_denorm_mode"),
                    (quad_sign_program(0, narrow, expose_scratch=True), "unbound raster operand"),
                ):
                    with self.subTest(narrow=narrow, message=message):
                        source.write_bytes(data)
                        result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 65, result.stderr)
                        self.assertIn(message, result.stderr)

    def test_straight_line_nested_selection_before_discard(self):
        from tools.check_direct_raster import program
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        with TemporaryDirectory() as tmp:
            for narrow in (False, True):
                mov = 0x300 if narrow else 0x400
                and_exec = 0x877e0000 if narrow else 0x87fe0000
                # Select odd columns, then discard the even rows within them.
                # Each surviving arm keeps its value through the final restore.
                code = [0xbe90007e | mov, 0xbe92007e | mov, 0x7e0c0f02, 0x360c0c81,
                        0x7e0e0f03, 0x7e10028b, 0x7da40c81, 0x360e0e81, 0xbe94007e | mov,
                        0x7da40e80, 0x8a107e10 if narrow else 0x8a907e10, 0xbf840006,
                        and_exec | 0x1014, 0x7e100297, and_exec | 0x1012, 0xf800180f, 0x08080808,
                        0xbf810000, 0xbefe0010 | mov, 0xf8001890, 0, 0xbf810000]
                data = program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 3)],
                               [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x302, wave32=narrow)
                source = Path(tmp) / "pixel.dxbc"
                source.write_bytes(data)
                with self.subTest(narrow=narrow):
                    result = subprocess.run([compiler, source, "--dxil-out", Path(tmp) / "pixel.dxil"],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_uniform_subset_kill_checks_its_condition_and_skipped_scalar(self):
        from tools.check_direct_raster import uniform_subset_kill_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        cases = [
            # A differing value across selected pixels cannot drive the wave branch.
            {"comparison_source": 0x7e120302},
            # The taken arm left s2 numeric. The other arm replaced it with a mask.
            {"write": 0x7e140202},
        ]
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for args in cases:
                with self.subTest(args=args):
                    source.write_bytes(uniform_subset_kill_program(**args))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)

    def test_varying_accumulator_cannot_supply_a_uniform_branch(self):
        from tools.check_direct_raster import program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # Both factors are 1, but the destination initially holds fragment X.
        words = (0x7e080302, 0x7e0a02f2, 0x56080b05, 0x7c0408f4, 0x87ea6a7e, 0x7e0c0297,
                 0xbf870001, 0x7e0c028b, 0xf800180f, 0x06040604, 0xbf810000)
        with TemporaryDirectory() as temp:
            source, out = Path(temp) / "input.dxbc", Path(temp) / "out.dxil"
            source.write_bytes(program(0, words, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                                       [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102))
            result = subprocess.run([compiler, source, "--dxil-out", out], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertIn("unbound raster operand Vgpr(6)", result.stderr)

    def test_pixel_uniform_join_requires_a_uniform_value_on_each_edge(self):
        from tools.check_direct_raster import program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # v4 is uniform before the branch. On one edge it receives pixel X,
        # so the old uniform value cannot reach a first-lane read at the join.
        code = (0xbe94047e, 0xbefe0a7e, 0x7e080281, 0xbf068008, 0xbf850001, 0x7e080302,
                0x7e180504, 0x7e08020c, 0xbefe0414, 0xf800180f, 0x04040404, 0xbf810000)
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            source.write_bytes(program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                                       [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102,
                                       user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]],
                                       bindings=[[2, 0, 500, 500]]))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertIn("first lane needs a uniform pixel value", result.stderr)

    def test_complement_cannot_reuse_scalar_overwritten_in_guarded_arm(self):
        from tools.check_direct_raster import program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # s16 starts at 9. One quad can replace it with a CBV word while a
        # different quad on the same guest wave goes straight to the other arm.
        code = (0xbe890380, 0xf4080004, 0xfa000000, 0xbe900389, 0x7e100f02, 0x36021083,
                0x7e080287, 0xd4c2000c, 0x02020281, 0xbe8c240c, 0xbf880003,
                0xf4200400, 0xfa000010, 0x7e080210, 0x8afe7e0c, 0xbf880001,
                0x7e080210, 0xbefe040c, 0xf800180f, 0x04040404, 0xbf810000)
        with TemporaryDirectory() as temp:
            source, out = Path(temp) / "input.dxbc", Path(temp) / "out.dxil"
            source.write_bytes(program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                                       [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102,
                                       user=[[3, 0, 1, 5, 8]], used=[[0x302, 0, 5, 0, 0x804]],
                                       bindings=[[2, 1, 5, 5]]))
            result = subprocess.run([compiler, source, "--dxil-out", out], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertIn("unbound raster operand Sgpr(16)", result.stderr)

    def test_interleaved_interpolation_uses_the_rasterizer_only_for_complete_pairs(self):
        from tools.check_direct_raster import program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        inputs = [("TEXCOORD", 0, 0, 3, 0, 3, 3)]
        target = [("SV_Target", 0, 64, 1, 0, 1, 0)]
        with TemporaryDirectory() as work:
            source, output = Path(work) / "input.dxbc", Path(work) / "out.hlsl"
            for between, pulled in ((0x7e140303, False),  # unrelated move from v3
                                    (0x0e140683, False),  # independent multiply with v3
                                    (0x0e140883, True),   # multiply reads the partial in v4
                                    (0x7e140304, True),   # reads the first partial from v4
                                    (0x7e020303, True)):  # overwrites the second weight in v1
                with self.subTest(between=hex(between)):
                    code = (0xc8100000, 0xc8140100, between, 0xc8150101, 0xc8110001,
                            0xf8001801, 4, 0xbf810000)
                    source.write_bytes(program(0, code, inputs, target, enabled=2))
                    subprocess.run([compiler, source, "--hlsl-out", output], check=True)
                    self.assertEqual("GetAttributeAtVertex(" in output.read_text(), pulled)

    def test_vertex_raw_srv_requires_a_complete_matching_argument(self):
        from tools.check_direct_raster import raw_vertex_program, raw_vertex_root

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        cases = {
            "missing user argument": {"user": []},
            "user register mismatch": {"user": [[1, 0, 2, 8, 10]]},
            "used argument offset": {"used": [[0x100, 1, 7, 1, 0xa04]]},
            "typed buffer": {"bindings": [[5, 3, 7, 7]]},
            "ambiguous register space": {"bindings": [[4, 3, 7, 7], [4, 2, 7, 7]]},
            "divergent vertex mask feeds wave branch": {"position_select": (0x87ea147e, 0xbf870001, 0xbf800000)},
            "divergent vertex mask feeds scalar condition": {"position_select": (0x87ea147e, 0x8596807e)},
            "union of varying masks feeds wave branch": {"position_select": (
                0x7d840080, 0x88ea6a14, 0xbf870001, 0xbf800000)},
            "overwritten high word feeds mask intersection": {"position_select": (
                0x7d8a0080, 0xbe950380, 0x8794146a)},
            "divergent vertex mask overwritten high word": {"position_select": (0xbe950380,)},
            "vertex arm missing a definition": {"position_arms": [(0x7e1202f0,), (0x7e1002f3,)]},
            "vertex arm overwrites the saved EXEC": {"position_arms": [(0xbe940380, 0x7e1202f0), (0x7e1202f3,)]},
            "scalar from first arm read in second": {"position_arms": [(0xbe8203f0, 0x7e120202), (0x7e120202,)]},
            "wave scalar written in divergent arms escapes": {
                "position_arms": [(0xbe8203f0,), (0xbe8203f3,)], "after_arms": (0x7e120202,)},
            "first lane reads vertex ID": {"condition": [0x7e120500]},
            "first lane reads overwritten uniform": {"condition": [0x7e120281, 0x7e120300, 0x7e140509]},
            "first lane has a varying incoming arm": {"condition": [0x7e120300, 0xbf840001, 0x7e120281, 0x7e140509]},
            "complement after high mask word changed": {"condition": [0xbe950380, 0x8aea147e]},
            "overwritten mask high word": {"condition": [0xbe950380]},
            "mask value used as numeric data": {"condition": [0x7e100214]},
            "short buffer extent": {"extent": 0xbe9203c0},
            "wrong buffer format": {"format_word": 0x11014fad},
            "pixel-only root SRV": {"root": raw_vertex_root(visibility=5)},
            "root UAV": {"root": raw_vertex_root(kind=4)},
            "vertex access denied": {"root": raw_vertex_root(flags=2)},
        }
        with TemporaryDirectory() as work:
            source = Path(work) / "input.dxbc"
            for name, args in cases.items():
                with self.subTest(name=name):
                    output = Path(work) / (name + ".dxil")
                    source.write_bytes(raw_vertex_program(**args))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0, result.stderr)
                    self.assertFalse(output.exists())

    def test_geometry_rejects_invalid_addresses_and_incomplete_vertices(self):
        from tools.check_direct_raster import geometry_code, geometry_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        cases = [(0x000a04b0, 0x000a04af, "geometry"),  # wrong primitive stride
                 (0xd8dc0100, 0xd8de0100, "GDS"),        # global data share
                 (0x0005040c, 0x0005000c, "unbound"),    # export packed vertex addresses as color
                 (0xd8380302, 0xd8380100, "unwritten")]  # overlap the preceding output pair
        with TemporaryDirectory() as work:
            for needle, replacement, reason in cases:
                with self.subTest(replacement=replacement):
                    code = geometry_code()
                    code[code.index(needle)] = replacement
                    source = Path(work) / "geometry.dxbc"
                    output = Path(work) / "geometry.dxil"
                    source.write_bytes(geometry_program(code))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertIn(reason, result.stderr)
                    self.assertFalse(output.exists())

    def test_vertex_heap_load_needs_all_four_descriptor_words(self):
        from tools.check_direct_raster import heap_vertex_code, heap_vertex_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # Overwrite the high descriptor word before the scalar or vector load.
        for instruction in (0xf4200208, 0xe0381000):
            code = heap_vertex_code()
            code.insert(code.index(instruction), 0xbe930380)
            with self.subTest(instruction=hex(instruction)), TemporaryDirectory() as tmp:
                source = Path(tmp) / "vertex.dxbc"
                output = Path(tmp) / "vertex.dxil"
                source.write_bytes(heap_vertex_program(code))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True)
                self.assertEqual(result.returncode, 65, result.stderr)
                self.assertFalse(output.exists())

    def test_vertex_store_requires_a_complete_restore_and_a_local_descriptor(self):
        from tools.check_direct_raster import vertex_store_code, vertex_store_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # Clobber the saved pair, restore from a different pair, jump into the
        # store, or consume a descriptor word as numeric data.
        for old, new in ((0xf4080404, 0xf4080304), (0xbefe040c, 0xbefe040e),
                         (0xbf880006, 0xbf880004), (0x7e02028e, 0x7e020210)):
            with self.subTest(instruction=hex(new)), TemporaryDirectory() as tmp:
                code = vertex_store_code(1)
                code[code.index(old)] = new
                source = Path(tmp) / "vertex.dxbc"
                output = Path(tmp) / "vertex.dxil"
                source.write_bytes(vertex_store_program(code))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True)
                self.assertEqual(result.returncode, 65, result.stderr)
                self.assertFalse(output.exists())

    def test_geometry_rejects_inaccessible_root_tables(self):
        from tools.check_direct_raster import geometry_code, geometry_program, geometry_root

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        with TemporaryDirectory() as work:
            for change in ({"visibility": 5}, {"flags": 0x10}, {"offset": 3}, {"kind": 0}):
                with self.subTest(change=change):
                    source = Path(work) / "geometry.dxbc"
                    output = Path(work) / "invalid.dxil"
                    source.write_bytes(geometry_program(geometry_code(), geometry_root(**change)))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)

    def test_pixel_resource_and_discard_proofs_reject_conflicting_operands(self):
        from examples.lanes.raster_fixture import PIXEL_CODE, PIXEL_RESOURCES, PIXEL_USED, PIXEL_USER
        from examples.lanes.raster_fixture import SAMPLER_PIXEL_CODE, SAMPLER_PIXEL_RESOURCES, SAMPLER_PIXEL_USED, SAMPLER_PIXEL_USER
        from tools.check_direct_raster import program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        output = [("SV_Target", 0, 64, 1, 0, 1, 0)]
        def table(code):
            return program(0, code, [], output, user=PIXEL_USER, used=PIXEL_USED, bindings=PIXEL_RESOURCES)

        sample = SAMPLER_PIXEL_CODE.index(0xf09c0108)
        # A taken branch skips the last literal offset. Folding that literal
        # into the sample would select the wrong texel.
        offset = (*SAMPLER_PIXEL_CODE[:sample], 0x7e040280, 0xbf068181, 0xbf850001, 0x7e040281,
                  0xf0dc010a, 0x00a10702, 0x504, *SAMPLER_PIXEL_CODE[sample + 2:])
        # The conditional write changes the texture descriptor on only one path.
        descriptor = (*SAMPLER_PIXEL_CODE[:sample], 0xbf068181, 0xbf850001, 0xbe840380,
                      *SAMPLER_PIXEL_CODE[sample:])
        def texture(code):
            return program(0, code, [], output, user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED,
                           bindings=SAMPLER_PIXEL_RESOURCES)
        # An unconditional jump bypasses the second offset definition.
        alternative_offset = (*SAMPLER_PIXEL_CODE[:sample], 0xbf068181, 0xbf850002, 0x7e040281,
                              0xbf820001, 0x7e040282, 0xf0dc010a, 0x00a10702, 0x504,
                              *SAMPLER_PIXEL_CODE[sample + 2:])
        def position(code):
            return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)], output, enabled=0x102)
        branch_tail = (0xbf860001, 0x7e080286, 0xf8001801, 4, 0xbf810000)
        def heap_texel(body):
            code = (0xbe800309, 0xbe810380, 0x8f028508, 0xf40c0100, 0x04000000,
                    0x7e080281, 0x7e0a0281, *body, 0xf8001801, 7, 0xbf810000)
            return program(0, code, [], output, user=[[0, 0, 1, 500, 8], [5, 0, 1, 0, 9]],
                           used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]], features=1 << 25)
        cases = {
            # In whole-quad mode, a buffer load addressed by fragment X can
            # differ between lanes even when its descriptor is wave-uniform.
            "first_lane_varying_buffer": program(0, (
                0xbe8a047e, 0xbefe0a7e, *PIXEL_CODE[:5], 0x7e000f02, 0xe0301000, 0x80010000,
                0xbf8c3f70, 0xbefe040a, 0x7e180500, 0x7e00020c, *PIXEL_CODE[8:]),
                [("SV_Position", 0, 1, 3, 0, 15, 1)], output, enabled=0x102, user=PIXEL_USER,
                used=PIXEL_USED, bindings=PIXEL_RESOURCES),
            "store_in_whole_quad_mode": program(0, (
                0xbefe0a7e, *SAMPLER_PIXEL_CODE[:4], 0x7e0c0f02, 0x7e0e0f03, 0x7e0802f4, 0x7e0a02f2,
                0xf0201f08, 0x00010206, 0xf8001801, 2, 0xbf810000),
                [("SV_Position", 0, 1, 3, 0, 15, 3)], output, enabled=0x302, user=SAMPLER_PIXEL_USER,
                used=[[0x303, 0, 0, 0, 0x10908]], bindings=[[6, 1, 0, 0]]),
            # The comparison inside the chain can be skipped by a whole wave.
            # Its SGPR pair cannot select an output after restoring the entry mask.
            "escaped_chain_predicate": position((
                0x7e060f02, 0x36060683, 0x7e08028a, 0xbe8a047e, 0x7daa0680, 0xbf880005,
                0x7e080294, 0x7daa0681, 0xd4c20000, 0x00020683, 0x7e08029e, 0xbefe040a,
                0xd5010004, 0x00015080, 0xf8001801, 4, 0xbf810000)),
            "heap_texel_unknown_type": heap_texel((0xf0000108, 0x00010704, 0xbf8c3f70)),
            "heap_texel_overwritten_word": heap_texel((0xbe8b0380, 0xf0000108, 0x00010704, 0xbf8c3f70, 0x060e0f07)),
            # Fragment X can differ across guest wave halves. A host-wave vote
            # cannot implement a guest-wide branch from this comparison.
            # A return in the taken arm has no color export. The other arm's
            # export cannot initialize it.
            "missing_exit_color": program(0, (0xbf068008, 0xbf850001, 0xbf810000,
                                              0x7e080283, 0xf8001801, 4, 0xbf810000), [], output,
                                          user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]],
                                          bindings=[[2, 0, 500, 500]]),
            # Whole-quad EXEC minus original coverage leaves only helpers.
            # The number and placement of these lanes depends on rasterization.
            "helper_only_vcc": position((0xbe8e047e, 0xbefe0a7e, 0x8aea0e7e, 0xbefe040e,
                                         0x7e080286, 0xbf870001, 0x7e080281, 0xf8001801, 4, 0xbf810000)),
            "varying_first_lane": position((0x7e100502, 0x7e080208, 0xf8001801, 4, 0xbf810000)),
            "varying_vcc": position((0x7e080281, 0x7e020280, 0x7d840280, 0x7d840480, *branch_tail)),
            "overwritten_broadcast": position((0x7e080281, 0x7e020280, 0x7e020302, 0x7d840280, *branch_tail)),
            "alternate_texel_offset": texture(alternative_offset),
            "conditional_texel_offset": texture(offset),
            "conditional_descriptor": texture(descriptor),
            "address": table((PIXEL_CODE[0], 0xbe810381, *PIXEL_CODE[2:])),
            "pointer_as_color": table((*PIXEL_CODE[:2], 0x7e000200, *PIXEL_CODE[8:])),
            "descriptor_as_color": table((*PIXEL_CODE[:5], 0x7e000204, *PIXEL_CODE[8:])),
            # EXECZ can jump over this scalar write. Its value is not defined on every wave.
            "skipped_scalar": position((0x7e0c0f02, 0x36020c81, 0xbe88047e, 0x7da40281,
                                        0xbf880002, 0xbe83038b, 0x7e080287, 0x8afe7e08,
                                        0x7e080203, 0xbefe0408, 0xf8001801, 4, 0xbf810000)),
            # The saved mask is a pair. A scalar write into its high word invalidates the restore.
            "clobbered_mask_high": position((0x7e0c0f02, 0x36020c81, 0xbe88047e, 0x7da40281,
                                             0xbe89038b, 0x7e080287, 0x8afe7e08, 0x7e08028b,
                                             0xbefe0408, 0xf8001801, 4, 0xbf810000)),
            # A 64-bit comparison also reads v7. Only v6 was initialized.
            "kill_pair_high": position((0xbe80047e, 0xbe84047e, 0x7e0c0280, 0x7de40c80,
                                        0x8a847e04, 0xbf840005, 0x87fe0400, 0x7e080297,
                                        0xf8001801, 4, 0xbf810000, 0xbefe0404, 0xf8001890, 0, 0xbf810000)),
            # Restoring the mask saved before the second kill would resurrect those pixels.
            "stale_survivors": position((0xbe84047e, 0xbefe0a7e, 0x7e0c0f02, 0x360c0c81,
                                         0x7da40c80, 0x8a847e04, 0xbf84000a, 0xbe860404, 0xbefe0a04,
                                         0x7da40c81, 0x8a847e04, 0xbf840005, 0xbefe0406,
                                         0x7e080297, 0xf8001801, 4, 0xbf810000, 0xbefe0404,
                                         0xf8001890, 0, 0xbf810000)),
            # A different branch destination would bypass the null export.
            "kill_target": program(0, (0xbe80047e, 0xbe84047e, 0x7e040280, 0x7da40480, 0x8a847e04,
                                      0xbf840004, 0x87fe0400, 0x7e080297, 0xf8001801, 4, 0xbf810000,
                                      0xbefe0404, 0xf8001890, 0, 0xbf810000), [], output),
        }
        with TemporaryDirectory() as work:
            for name, data in cases.items():
                with self.subTest(name=name):
                    file = Path(work) / name
                    file.write_bytes(data)
                    dxil = file.with_suffix(".dxil")
                    run = subprocess.run([compiler, file, "--dxil-out", dxil], capture_output=True)
                    self.assertEqual(run.returncode, 65, run.stderr)
                    self.assertFalse(dxil.exists())
