#!/usr/bin/env python3
"""Run every self-contained GPU check of the shader translator.

Each check assembles or builds synthetic console programs, translates them,
runs the result on the GPU and compares every output word with a reference
model. No game data is used. Builds the translator's example emitters first.

The checks of the retired direct DXIL backend run only with `--direct`, which
builds the translator with its `direct-dxil` feature.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_tuxbox.jobs import check_jobs  # noqa: E402
MANIFEST = ROOT / "tools/shader-compiler/Cargo.toml"
TARGET = "x86_64-unknown-linux-gnu"

class Check:
    """One tool and where its program comes from.

    `emitter` names an example binary, or `xshader` for the compiler itself.
    `capture` names a unit test that prints the translation the tool runs and
    the option that takes it. A capture taken with `--direct`, and the
    `direct_extra` options, add the retired direct backend's program to a
    check; `direct` marks a check of nothing else.
    """

    def __init__(self, tool, *, emitter=None, capture=None, llvm=False, dxc=False, dxv=False, extra=(),
                 direct=False, direct_extra=()):
        self.tool, self.emitter, self.capture = tool, emitter, capture
        self.llvm, self.dxc, self.dxv, self.extra = llvm, dxc, dxv, extra
        self.direct, self.direct_extra = direct, direct_extra

    def captures(self, direct):
        """Whether this run takes the unit test's program."""
        return bool(self.capture) and (direct or self.capture[1] != "--direct")


def assembled(tool, *extra):
    return Check(tool, emitter="packed_integer", llvm=True, dxc=True, extra=extra)


CHECKS = {
    "alu": assembled("check_basic_alu_gpu"),
    "float-forms": assembled("check_float_forms_gpu"),
    "ordinary-integer": assembled("check_ordinary_integer_gpu"),
    "packed-integer": assembled("check_packed_integer_gpu"),
    "packed-saturate": assembled("check_packed_integer_gpu", "--clamp"),
    "packed-chain": assembled("check_packed_chain_gpu"),
    "packed-chain-saturate": assembled("check_packed_chain_gpu", "--include-saturate"),
    "packed-chain-unoptimized": assembled("check_packed_chain_gpu", "--optimization", "O0"),
    "sad-mad64": assembled("check_sad_mad64_gpu"),
    "scalar-masks": assembled("check_scalar_masks_gpu"),
    "byte-sad": assembled("check_byte_sad_gpu"),
    "half-exact": assembled("check_half_exact_gpu"),
    "f64": assembled("check_f64_exact_gpu"),
    "rdna2-gaps": assembled("check_rdna2_gaps_gpu"),
    "swizzle": Check("check_compute_swizzle", emitter="compute_swizzle"),
    "swizzle-loop": Check("check_compute_swizzle_loop", emitter="compute_swizzle_loop"),
    "swizzle-loop-step": Check("check_compute_swizzle_loop_step", emitter="compute_swizzle_loop_step",
                               capture=("direct_swizzle_loop_step_for_the_gpu_check", "--direct")),
    "derivative-lanes": Check("check_derivative_lanes_gpu", emitter="derivative_lanes", dxc=True),
    "readlane": Check("check_readlane_gpu", emitter="readlane_probe", dxc=True),
    **{f"wave-extrema-{width}": Check("check_wave_extrema", emitter="wave_extrema", dxc=True,
                                      extra=("--width", str(width)))
       for width in (32, 64)},
    **{f"wave-f16-sum-{width}": Check("check_wave_f16_sum", emitter="wave_f16_sum", dxc=True,
                                      extra=("--width", str(width)))
       for width in (32, 64)},
    **{f"wave-guard-{width}-{variant}": Check("check_wave_guard", emitter="wave_guard",
                                              extra=("--width", str(width), "--variant", variant))
       for width in (32, 64) for variant in ("original", "chain", "chain-zero", "result-chain")},
    "wave-guard-64-2d": Check("check_wave_guard", emitter="wave_guard",
                              extra=("--width", "64", "--group", "8", "8", "1")),
    "wave-guard-64-3d": Check("check_wave_guard", emitter="wave_guard",
                              extra=("--width", "64", "--group", "4", "4", "4")),
    "lockstep": Check("check_lockstep_gpu", emitter="lockstep", llvm=True, dxc=True),
    "lds-bounds": Check("check_lds_bounds_gpu", emitter="lds_bounds", dxc=True,
                        capture=("direct_lds_waits_for_the_gpu_check", "--direct")),
    "image-cmpswap": Check("check_image_cmpswap_gpu", emitter="image_cmpswap", llvm=True, dxc=True),
    "paired-wave64": Check("check_paired_wave64", emitter="paired_wave64", llvm=True, dxc=True),
    "lds-histogram-sort": Check("check_lds_histogram_sort", emitter="xshader", llvm=True, dxc=True),
    "descriptor-waterfall": Check("check_descriptor_waterfall", emitter="descriptor_waterfall", llvm=True, dxc=True),
    "mask-ballots": Check("check_mask_ballots_gpu", emitter="mask_ballots", llvm=True, dxc=True),
    "float-compares": Check("check_float_compares_gpu", emitter="mask_ballots", llvm=True, dxc=True),
    "wave64-padded-group": Check("check_wave64_padded_group", emitter="padded_group", llvm=True, dxc=True),
    "key-counts": Check("check_key_counts_gpu", emitter="key_counts", dxc=True),
    "dpp8-exchange": Check("check_dpp8_exchange", emitter="lone_lane_probe", dxc=True),
    **{f"dpp8-exchange-{layout}": Check("check_dpp8_exchange", emitter="lone_lane_probe", dxc=True,
                                       extra=("--layout", layout))
       for layout in ("2d", "3d")},
    **{f"dpp8-multiwave-{layout}": Check("check_dpp8_exchange", emitter="lone_lane_probe", dxc=True,
                                        extra=("--layout", layout, "--multiwave"))
       for layout in ("linear", "2d", "3d")},
    "pixel-heap-offsets": Check("check_pixel_heap_offsets", emitter="pixel_heap_offsets", dxc=True),
    "heap-lod": Check("check_heap_lod_gpu", emitter="heap_lod", dxc=True),
    "straight-pixel-quads": Check("check_straight_pixel_quads", emitter="straight_pixel_quads", dxc=True),
    "quad-guard": Check("check_quad_guard_gpu", emitter="quad_guard", dxc=True),
    "pixel-wave-or": Check("check_pixel_wave_or_gpu", emitter="pixel_wave_or", dxc=True),
    "pixel-light-loop": Check("check_pixel_light_loop", emitter="pixel_light_loop", dxc=True),
    "pixel-interp": Check("check_pixel_interp", emitter="pixel_interp", dxc=True),
    "translated-mesh": Check("check_translated_mesh_gpu", emitter="xshader", llvm=True, dxc=True,
                             direct_extra=("--direct",)),
    "bvh64-query": Check("check_bvh64_query", dxc=True,
                         capture=("bvh64_walk_for_the_gpu_check", "--hlsl")),
    "bvh32-query": Check("check_bvh64_query", dxc=True,
                         capture=("bvh32_walk_for_the_gpu_check", "--hlsl")),
    "pixel-link": Check("check_portable_pixel_link", emitter="xshader", dxc=True),
    "pixel-link-slot86": Check("check_slot86_portable_link", emitter="xshader", dxc=True),
    "raw-index": Check("check_raw_index",
                       capture=("proven_byte_index_emits_addresses_without_widening_loads", "--hlsl")),
    "third-table-atomic": Check("check_third_table_atomic",
                              capture=("third_compute_table_recovers_a_proven_atomic_uav", "--hlsl")),
    "root-srv-remap": Check("check_raw_index",
                            capture=("compute_root_srv_uses_the_pipeline_register_not_the_shader_register", "--hlsl"),
                            extra=("--root-srv-remap",)),
    "pixel-code-offset": Check("check_pixel_code_offset",
                               capture=("pixel_embedded_table_offset_is_bounded_and_aligned", "--hlsl"), dxc=True),
    "buffer-loads": Check("check_buffer_loads", capture=("buffer_loads_for_the_gpu_check", "--hlsl")),
    "direct-sample-lod": Check("check_image_ops", capture=("direct_compute_sample_lod_for_the_gpu_check", "--direct"),
                               direct=True),
    "image-ops": Check("check_image_ops", capture=("image_ops_for_the_gpu_check", "--hlsl")),
    "image-d16-integer": Check("check_image_ops", capture=("integer_d16_images_for_the_gpu_check", "--hlsl")),
    "direct-raster": Check("check_direct_raster", emitter="xshader", dxv=True, direct=True),
    "direct-heap-bitmap": Check("check_direct_heap_bitmap", emitter="xshader", dxc=True, direct=True),
    "direct-readlane-loop": Check("check_direct_readlane_loop", emitter="xshader", llvm=True, dxc=True, direct=True),
    "direct-heap-stride": Check("check_direct_heap_stride", emitter="xshader", dxc=True, direct=True),
    "direct-buffer-count": Check("check_buffer_count", capture=("direct_buffer_counts_for_the_gpu_check", "--direct"),
                                 direct=True),
    "direct-descriptor-size": Check("check_descriptor_size",
                                    capture=("direct_descriptor_size_for_the_gpu_check", "--direct"), direct=True),
    "buffer-count": Check("check_buffer_count",
                          capture=("buffer_record_counts_for_the_gpu_check", "--hlsl")),
    "descriptor-size": Check("check_descriptor_size",
                             capture=("texture_size_from_descriptor_fields_for_the_gpu_check", "--hlsl")),
    "dynamic-cbv": Check("check_dynamic_cbv", capture=("bounded_dynamic_cbv", "--hlsl"), dxc=True),
    "dynamic-code-offset": Check("check_dynamic_code_offset",
                                 capture=("bounded_runtime_code_offset", "--hlsl")),
    "wide-atomic": Check("check_wide_atomic",
                         capture=("verified_atomic_does_not_depend_on_shader_name", "--body")),
    "wide-atomic-nsa": Check("check_wide_atomic",
                             capture=("verified_nsa_atomic_uses_the_encoded_second_coordinate", "--body"),
                             extra=("--non-sequential",)),
    "wide-read": Check("check_wide_atomic",
                       capture=("a_two_word_read_beside_the_atomics_reads_the_wide_texel", "--body"),
                       extra=("--read",)),
    "wide-returning": Check("check_wide_atomic",
                            capture=("a_returning_atomic_gives_back_the_previous_texel", "--body"),
                            extra=("--returning",)),
}
CARGO = ["--release", "--locked", "--target", TARGET, "--manifest-path", str(MANIFEST),
         "--target-dir", str(ROOT / "build/shader-compiler")]
DIRECT_FEATURE = ["--features", "direct-dxil"]


def selected(only, direct):
    """The checks to run: those named, or every check of the backends built."""
    names = list(only or (name for name, check in CHECKS.items() if direct or not check.direct))
    retired = [name for name in names if CHECKS[name].direct and not direct]
    if retired:
        raise ValueError(f"{', '.join(retired)} check the retired direct DXIL backend: pass --direct")
    return names


def build_emitters(direct=False):
    """Build the compiler and the example emitters. Returns each one's path."""
    command = ["cargo", "build", *CARGO, *(DIRECT_FEATURE if direct else []), "--bins"]
    examples = sorted({check.emitter for check in CHECKS.values()} - {None, "xshader"})
    for example in examples:
        command += ["--example", example]
    subprocess.run(command, check=True, cwd=ROOT)
    release = ROOT / "build/shader-compiler" / TARGET / "release"
    return {"xshader": release / "xshader", **{name: release / "examples" / name for name in examples}}


def printed_block(output):
    """The first text a unit test printed between `BEGIN_x` and `END_x` lines."""
    # The test harness may print the test's name on the line the marker starts.
    found = re.search(r"BEGIN_(\w+)[^\n]*\n(.*?)^END_\1\b", output, re.MULTILINE | re.DOTALL)
    if not found:
        raise ValueError("the unit test printed no program")
    return found.group(2)


def capture(test, path, direct=False):
    """Save the program that the shader compiler's unit test `test` prints."""
    features = DIRECT_FEATURE if direct else []
    run = subprocess.run(["cargo", "test", *CARGO, *features, "--lib", test, "--", "--nocapture", "--test-threads=1"],
                         check=True, cwd=ROOT, capture_output=True, text=True, timeout=600)
    path.write_text(printed_block(run.stdout))


def capture_path(name, work):
    suffix = "txt" if CHECKS[name].capture[1] == "--direct" else "hlsl"
    return work / f"{name}.{suffix}"


def command_for(name, emitters, tools, host, work, direct=False):
    check = CHECKS[name]
    command = [sys.executable, str(ROOT / "tools" / f"{check.tool}.py"), *check.extra]
    if direct:
        command += check.direct_extra
    if check.emitter:
        command += ["--emitter", str(emitters[check.emitter])]
    if check.captures(direct):
        command += [check.capture[1], str(capture_path(name, work))]

    if check.llvm:
        command += ["--llvm-mc", str(tools["llvm-mc"])]
    if check.dxc:
        command += ["--dxc", str(tools["dxc"])]
    if check.dxc or check.dxv or (check.captures(direct) and check.capture[1] == "--direct"):
        command += ["--dxv", str(tools["dxv"])]
    for option, value in host.items():
        command += [f"--{option}", str(value)]
    return command + ["--work", str(work / name), "--output", str(work / f"{name}.json")]


def vulkan_device(adapter, summary):
    """The fields `vulkaninfo --summary` lists for a PCI vendor:device ID, or None."""
    wanted = tuple(int(part, 16) for part in adapter.split(":"))
    for block in re.split(r"^GPU\d+:\s*$", summary, flags=re.MULTILINE)[1:]:
        fields = dict(re.findall(r"^\s*(vendorID|deviceID|deviceName|deviceUUID)\s*=\s*(.+?)\s*$", block, re.MULTILINE))
        if (int(fields.get("vendorID", "-1"), 16), int(fields.get("deviceID", "-1"), 16)) == wanted:
            return fields
    return None


def vulkan_device_name(adapter, summary):
    """The device name `vulkaninfo --summary` lists for a PCI vendor:device ID, or None."""
    return (vulkan_device(adapter, summary) or {}).get("deviceName")


def device_filter(fields):
    """The environment that makes DXVK expose only this device.

    A Proton guest can see a device under another name than the host prints:
    "AMD Radeon RX 6900 XT (RADV NAVI21)" on the host was
    "Radeon RX 6800/6800 XT / 6900 XT" in the guest. The device UUID is the
    same on both sides, so filter by it. DXVK compares the UUID as 32 hex
    digits. Without a UUID, fall back to the name.
    """
    uuid = re.sub(r"[^0-9a-f]", "", fields.get("deviceUUID", "").lower())
    if len(uuid) == 32:
        return {"DXVK_FILTER_DEVICE_UUID": uuid}
    name = fields.get("deviceName")
    return {"VKD3D_FILTER_DEVICE_NAME": name, "DXVK_FILTER_DEVICE_NAME": name} if name else {}


def select_adapter(adapter):
    """Have DXVK expose only the requested adapter.

    The guests create their device on the default adapter, so on a machine
    with several GPUs they would otherwise run on whichever one comes first.
    """
    try:
        summary = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True,
                                 timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    fields = vulkan_device(adapter, summary)
    if not fields:
        return None
    os.environ.update(device_filter(fields))
    return fields.get("deviceName")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("provider", "proton", "prefix", "compiler-dir", "dxc", "work"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--llvm-mc", default="llvm-mc")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--only", choices=tuple(CHECKS), action="append")
    ap.add_argument("--direct", action="store_true",
                    help="also check the retired direct DXIL backend (builds xshader with direct-dxil)")
    a = ap.parse_args(argv)
    try:
        names = selected(a.only, a.direct)
    except ValueError as error:
        ap.error(str(error))
    llvm_mc = shutil.which(a.llvm_mc)
    if not llvm_mc:
        ap.error("install llvm-mc from LLVM, or pass --llvm-mc")
    dxc = a.dxc.resolve()
    tools = {"llvm-mc": llvm_mc, "dxc": dxc, "dxv": dxc.with_name("dxv")}
    if not (dxc.is_file() and tools["dxv"].is_file()):
        ap.error("--dxc must name a DXC with dxv beside it")
    work = a.work.resolve()
    if work.exists():
        ap.error("choose a fresh work directory")
    work.mkdir(parents=True)
    emitters = build_emitters(a.direct)
    device = select_adapter(a.adapter)
    print(f"adapter {a.adapter.lower()}: {device or 'default Vulkan device (vulkaninfo did not list it)'}",
          flush=True)
    host = {"provider": a.provider.resolve(), "proton": a.proton.resolve(), "prefix": a.prefix.resolve(),
            "compiler-dir": a.compiler_dir.resolve(), "adapter": a.adapter.lower()}
    def run_check(name):
        started = monotonic()
        log = work / f"{name}.log"
        with log.open("w") as stream:
            try:
                if CHECKS[name].captures(a.direct):
                    capture(CHECKS[name].capture[0], capture_path(name, work), a.direct)
                status = subprocess.run(command_for(name, emitters, tools, host, work, a.direct), cwd=ROOT,
                                        stdout=stream, stderr=subprocess.STDOUT, timeout=600).returncode
            except subprocess.TimeoutExpired:
                status = "timed out"
            except (subprocess.CalledProcessError, ValueError) as error:
                stream.write(f"{error}\n")
                status = "no program"
        lines = log.read_text(errors="replace").strip().splitlines()
        summary = lines[-1][:300] if lines else ""
        row = {"check": name, "passed": status == 0, "seconds": round(monotonic() - started, 1),
               "summary": summary}
        return row, lines

    results = []
    # Each check has its own work directory, Wine prefix and sandbox. Results are
    # reported in the listed order.
    with ThreadPoolExecutor(check_jobs()) as pool:
        for row, lines in pool.map(run_check, names):
            results.append(row)
            print(f"{'PASS' if row['passed'] else 'FAIL'}  {row['check']}  {row['summary']}", flush=True)
            if not row["passed"]:
                print("\n".join(lines[-12:]), flush=True)
    passed = all(row["passed"] for row in results)
    (work / "summary.json").write_text(json.dumps(
        {"schema": 1, "adapter": host["adapter"], "passed": passed, "checks": results}, indent=2) + "\n")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
