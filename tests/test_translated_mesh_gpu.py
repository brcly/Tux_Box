from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest
from tools.retired_direct import direct_compiler
from tools.check_translated_mesh_gpu import CASES, assemble, program, shader, validate

class TranslatedMeshControlTests(unittest.TestCase):
    def test_mesh_heap_declaration_requires_the_feature_bit(self):
        from examples.lanes.raster_fixture import mesh_heap_read
        compiler = direct_compiler()
        if not compiler:
            self.skipTest("requires xshader")
        data = mesh_heap_read()
        count, = struct.unpack_from("<I", data, 28)
        feature = next(at + 8 for at in struct.unpack_from(f"<{count}I", data, 32)
                       if data[at:at + 4] == b"SFI0")
        with TemporaryDirectory() as work:
            source, output = Path(work) / "mesh.dxbc", Path(work) / "mesh.dxil"
            for enabled in (True, False):
                with self.subTest(enabled=enabled):
                    changed = bytearray(data)
                    if not enabled:
                        struct.pack_into("<Q", changed, feature, 0)
                    source.write_bytes(changed)
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0 if enabled else 65, result.stderr)

    def test_mesh_declared_bindings_match_the_verified_root(self):
        compiler = direct_compiler()
        assembler = shutil.which("llvm-mc")
        if not compiler or not assembler:
            self.skipTest("requires xshader and llvm-mc")
        words = assemble(assembler, program(3, bound=True))
        with TemporaryDirectory() as work:
            outputs = []
            for rooted in (True, False):
                source, output = Path(work) / "mesh.dxbc", Path(work) / "mesh.dxil"
                source.write_bytes(shader(words, bound=True, rooted=rooted))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                outputs.append(output.read_bytes())
            self.assertEqual(outputs[0], outputs[1])

    def test_cross_wave_triangle_and_invalid_index(self):
        self.assertIn("v_mov_b32 v27, 0x4210440", program(67))
        self.assertIn("v_cmp_eq_u32 vcc, 127, v26", program(128, True))
        self.assertIn("ds_swizzle_b32 v26, v25 offset:0x41f", program(128, True))
        self.assertIn("v_mov_b32 v27, 0x300400", program(3, bad_index=True))

    def test_guarded_half_position(self):
        for count in (3, 67, 128):
            src = program(count, half=True)
            self.assertIn("v_cmpx_gt_u32 s20, v1", src)
            self.assertIn("v_cvt_f16_f32 v7, v21", src)
            self.assertIn("v_cvt_f32_f16 v7, v7", src)
            self.assertIn("exp pos0 v7,v22,v23,v24 done", src)
            self.assertNotIn("v_cvt_f16_f32", program(count))

    def test_wide_case_exports_every_element(self):
        src = program(128, wide=18)
        self.assertIn("s_cbranch_execz 38\nexp pos0 v21,v22,v23,v24 done\nexp param0 v21,v22,v30,off", src)
        self.assertIn("exp param17 v21,v22,v47,off", src)
        self.assertNotIn("exp param", program(128))
        self.assertIn("exp param19 v21,v22,v49,off", program(128, wide=20))
        self.assertIn("wide-128", CASES)
        self.assertIn("widest-128", CASES)

    def test_direct_mesh_translates_a_vertex_count_guard(self):
        compiler = direct_compiler()
        assembler = shutil.which("llvm-mc")
        if not compiler or not assembler:
            self.skipTest("requires xshader and llvm-mc")
        with TemporaryDirectory() as work:
            for half in (False, True):
                with self.subTest(half=half):
                    source, output = Path(work) / "mesh.dxbc", Path(work) / f"half-{half}.dxil"
                    source.write_bytes(shader(assemble(assembler, program(67, half=half))))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(output.exists())

    def test_direct_mesh_requires_each_clip_and_packed_parameter_channel(self):
        compiler = direct_compiler()
        assembler = shutil.which("llvm-mc")
        if not compiler or not assembler:
            self.skipTest("requires xshader and llvm-mc")
        assembly = program(3, clip_attributes=True)
        cases = {
            "complete": assembly,
            "missing clip distance": assembly.replace("exp pos1 v24,v21,", "exp pos1 v24,off,"),
            "missing packed channel": assembly.replace("exp param0 v30,v31,v32,v33", "exp param0 v30,v31,v32,off"),
        }
        with TemporaryDirectory() as work:
            for name, code in cases.items():
                with self.subTest(name=name):
                    source, output = Path(work) / "mesh.dxbc", Path(work) / (name + ".dxil")
                    source.write_bytes(shader(assemble(assembler, code), clip_attributes=True))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0 if name == "complete" else 65, result.stderr)
                    self.assertEqual(output.exists(), name == "complete")

    def test_direct_mesh_scratch_read_needs_its_own_write(self):
        compiler = direct_compiler()
        assembler = shutil.which("llvm-mc")
        if not compiler or not assembler:
            self.skipTest("requires xshader and llvm-mc")
        code = program(3, scratch=True).replace("s_setreg_imm32_b32 hwreg(21)", "s_setreg_imm32_b32 hwreg(20)")
        with TemporaryDirectory() as work:
            source, output = Path(work) / "mesh.dxbc", Path(work) / "mesh.dxil"
            source.write_bytes(shader(assemble(assembler, code)))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65)
            self.assertIn("uninitialized raster scratch register", result.stderr)
            self.assertFalse(output.exists())

    def test_raw_mesh_requires_the_complete_bound_descriptor(self):
        compiler = direct_compiler()
        assembler = shutil.which("llvm-mc")
        if not compiler or not assembler:
            self.skipTest("requires xshader and llvm-mc")
        assembly = program(3, bound=True)
        bad_code = {
            "stride": ("s_or_b32 s25, s25, 0x10000", "s_mov_b32 s25, s25"),
            "high": ("s_mov_b32 s25, s9", "s_mov_b32 s25, s8"),
            "extent": ("s_mov_b32 s26, -1", "s_mov_b32 s26, 64"),
            "format": ("0x11014fac", "0x11014fad"),
            "data": ("v_mov_b32 v28, s28", "v_mov_b32 v28, s24"),
        }
        words = assemble(assembler, assembly)
        valid = shader(words, bound=True)
        cases = {label: shader(assemble(assembler, assembly.replace(old, new)), bound=True)
                 for label, (old, new) in bad_code.items()}
        count, = struct.unpack_from("<I", valid, 28)
        root = next(at + 8 for at in struct.unpack_from(f"<{count}I", valid, 32) if valid[at:at+4] == b"RTS0")
        for label, offset, value in (("deny mesh", 20, 512), ("pixel visibility", 40, 5),
                                     ("wrong kind", 36, 2), ("short constants", 84, 1)):
            changed = bytearray(valid)
            struct.pack_into("<I", changed, root + offset, value)
            cases[label] = changed
        with TemporaryDirectory() as work:
            source = Path(work) / "mesh.dxbc"
            for label, data in {"valid": valid, **cases}.items():
                with self.subTest(label=label):
                    source.write_bytes(data)
                    output = Path(work) / (label + ".dxil")
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0 if label == "valid" else 65, result.stderr)
                    self.assertEqual(output.exists(), label == "valid")

    def test_heap_read_and_indexed_read_use_the_mesh_pipeline_root(self):
        from examples.lanes.raster_fixture import MESH_HEAP_READ_CODE, mesh_heap_read, mesh_heap_stride, pack
        compiler = direct_compiler()
        if not compiler:
            self.skipTest("requires xshader")
        # b500, followed by the runtime's slot map at t0,space32766 and,
        # for indexed buffer reads, its stride table at t1,space32766.
        def root(strides=False, flags=0x400, visibility=0, bitmap=None):
            params = [(1, 0, (500, 0, 1)), (3, visibility, (0, 32766, 2))]
            if bitmap is not None:
                params.append((4, bitmap, (0, 32766, 2)))
            if strides:
                params.append((3, visibility, (1, 32766, 2)))
            at = 24 + 12 * len(params)
            headers, payload = [], []
            for kind, visible, words in params:
                headers.extend([kind, visible, at + 4 * len(payload)])
                payload.extend(words)
            return pack([2, len(params), 24, 0, 0, flags, *headers, *payload])
        changed_upper = (*MESH_HEAP_READ_CODE[:12], 0xbe890381, *MESH_HEAP_READ_CODE[12:])
        def first_at_index_and_offset(byte_offset):
            # The first vector word supplies the structured index. The second
            # supplies a byte offset, which may vary before the first-lane broadcast.
            load = (0x7e400280, byte_offset, 0xe0303000, 0x80031e20, 0xbf8c3f70, 0x7e54051e)
            return mesh_heap_read((*MESH_HEAP_READ_CODE[:15], *load, *MESH_HEAP_READ_CODE[18:]))

        cases = (
            ("written upper address", mesh_heap_read(changed_upper), root(), False),
            ("mapped", mesh_heap_read(), root(), True),
            ("strided", mesh_heap_stride(), root(strides=True), True),
            ("uniform index and offset", first_at_index_and_offset(0x7e420280), root(strides=True), True),
            ("lane-dependent byte offset", first_at_index_and_offset(0x7e420301), root(strides=True), True),
            ("pixel-only bitmap", mesh_heap_read(), root(bitmap=5), True),
            ("stride after pixel-only bitmap", mesh_heap_stride(), root(strides=True, bitmap=5), True),
            ("visible bitmap requires tracking", mesh_heap_read(), root(bitmap=7), False),
            ("missing stride", mesh_heap_stride(), root(), False),
            ("mesh denied", mesh_heap_read(), root(flags=0x600), False),
            ("fixed heap", mesh_heap_read(), root(flags=0), False),
            ("pixel-only map", mesh_heap_read(), root(visibility=5), False),
        )
        with TemporaryDirectory() as work:
            source, signature = Path(work) / "mesh.dxbc", Path(work) / "root"
            for name, code, layout, valid in cases:
                with self.subTest(name=name):
                    source.write_bytes(code)
                    signature.write_bytes(layout)
                    output = Path(work) / (name + ".dxil")
                    result = subprocess.run([compiler, source, "--root", signature, "--dxil-out", output],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0 if valid else 65, result.stderr)
                    self.assertEqual(output.exists(), valid)

    def test_mesh_first_lane_buffer_read_requires_a_converged_broadcast(self):
        compiler = direct_compiler()
        assembler = shutil.which("llvm-mc")
        if not compiler or not assembler:
            self.skipTest("requires xshader and llvm-mc")
        code = program(3, bound=True, first_load=True)
        with TemporaryDirectory() as work:
            source = Path(work) / "mesh.dxbc"
            read = "v_readfirstlane_b32 s28, v28"
            for name, address, exchange, valid in (
                ("uniform", "4", read, True),
                ("varying", "v1", read, True),
                ("masked", "v1", "v_cmpx_eq_u32 1, v1\n" + read, False),
                ("wave branch", "v1", "s_cmp_eq_u32 s1, 0\ns_cbranch_scc0 1\n" + read, False),
            ):
                with self.subTest(name=name):
                    assembly = code.replace("v_mov_b32 v28, 4", f"v_mov_b32 v28, {address}").replace(read, exchange)
                    source.write_bytes(shader(assemble(assembler, assembly), bound=True))
                    out = Path(work) / (name + ".dxil")
                    result = subprocess.run([compiler, source, "--dxil-out", out], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0 if valid else 65, result.stderr)
                    if not valid:
                        self.assertIn("v_readfirstlane_b32", result.stderr)
                    self.assertEqual(out.exists(), valid)

    def test_direct_mesh_branch_requires_initialized_values_on_each_path(self):
        compiler = direct_compiler()
        assembler = shutil.which("llvm-mc")
        if not compiler or not assembler:
            self.skipTest("requires xshader and llvm-mc")
        code = program(67, branch=True)
        cases = (
            ("one arm only", "s_mov_b32 s30, 2.0", "s_nop 0", "unbound raster operand Sgpr(30)"),
            ("partial EXEC", "s_mov_b64 exec, s[40:41]", "s_mov_b32 s41, 0\ns_mov_b64 exec, s[40:41]", "saved wave mask"),
            ("back edge", "s_cbranch_scc0 2", "s_cbranch_scc0 -2", "backward mesh branch"),
        )
        with TemporaryDirectory() as work:
            source, output = Path(work) / "mesh.dxbc", Path(work) / "mesh.dxil"
            for name, old, new, reason in cases:
                with self.subTest(name=name):
                    source.write_bytes(shader(assemble(assembler, code.replace(old, new))))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertIn(reason, result.stderr)
                    self.assertFalse(output.exists())

    def test_every_case_and_adapter_required(self):
        fields = {f"{case}_{clip}{suffix}": "10de:2704" if suffix else "64"
                  for case in CASES for clip in ("full", "clipped") for suffix in ("", "_adapter")}
        self.assertTrue(validate(0, fields, "10de:2704"))
        self.assertFalse(validate(1, fields, "10de:2704"))
        fields["swizzle-67_full"] = "63"
        self.assertFalse(validate(0, fields, "10de:2704"))
        fields["swizzle-67_full"] = "64"
        fields.pop("plain-3_full_adapter")
        self.assertFalse(validate(0, fields, "10de:2704"))
