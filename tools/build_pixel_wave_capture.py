#!/usr/bin/env python3
"""Build the offscreen pixel-wave recorder using a locally installed Scarlett GDK.

Launch WaveCapture from the loose layout on a Series development kit. Copy
D:\\TuxBoxPixelWaves-*.json from developer scratch and pass the individual
archive to survey_pixel_wave_layouts.py, check_pixel_wave_replay.py
(--load-capture), or check_pixel_range_election.py (--membership).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build import Toolchain, solid_png
from tools.check_pixel_wave_replay import REFERENCE, VERTEX, SPLIT_VERTEX, guest
from tools.shader_harness import load_config

SOURCE = REFERENCE / "pixel-wave/capture.cpp"


def shader_header(work, compiler, *, scarlett):
    sources = {"vertex": VERTEX, "edge": VERTEX, "split": SPLIT_VERTEX,
               "pixel": (REFERENCE / "pixel-wave/branch_capture.hlsl").read_text()}
    for name, source in sources.items():
        (work / (name + ".hlsl")).write_text('[RootSignature("")]\n' + source)

    def compile_shader(output, profile, source, *options):
        subprocess.run([*compiler, "-T", profile, "-E", "main", *options, source + ".hlsl",
                        "-Fo", output + ".cso"], cwd=work, check=True)

    for name, scale in (("vertex", 3), ("edge", 1), ("split", 0)):
        compile_shader(name, "vs_6_0", name, "-D", f"SCALE={scale}")
    widths = (32, 64) if scarlett else (0,)
    for width in widths:
        options = ["-D", f"__XBOX_ENABLE_WAVE32={int(width == 32)}"] if scarlett else []
        compile_shader(f"wave{width}", "ps_6_6", "pixel", *options)
    (work / "root.hlsl").write_text('#define EMPTY_ROOT ""\n')
    subprocess.run([*compiler, "-T", "rootsig_1_1", "-E", "EMPTY_ROOT", "root.hlsl", "-Fo", "root.cso"],
                   cwd=work, check=True)

    def bytecode(name):
        return "{" + f"{name}_bytes, sizeof({name}_bytes)" + "}"

    vertices = ("vertex", "edge", "split")
    pixels = [f"wave{width}" for width in widths]
    with (work / "capture_shaders.h").open("w") as header:
        for name in (*vertices, *pixels, "root"):
            data = (work / (name + ".cso")).read_bytes()
            header.write(f"alignas(16) static const unsigned char {name}_bytes[] = {{\n")
            for i in range(0, len(data), 32):
                header.write(",".join(map(str, data[i:i + 32])) + ",\n")
            header.write("};\n")
        for array, names in (("vertex", vertices), ("pixel", pixels)):
            header.write(f"static const D3D12_SHADER_BYTECODE {array}_code[] = {{"
                         + ", ".join(map(bytecode, names)) + "};\n")
        header.write("static const unsigned requested_widths[] = {" + ", ".join(map(str, widths)) + "};\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--gdk-edition", type=Path, help="edition directory containing GXDK and xbox")
    target.add_argument("--desktop-config", type=Path, help="run the same recorder on the configured desktop adapters")
    parser.add_argument("--out", required=True, type=Path, help="loose deployment directory or desktop archive file")
    parser.add_argument("--onecore-crt", type=Path,
                        help="Visual C++ redist onecore/x64/Microsoft.VC*.CRT directory")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.desktop_config:
        if args.onecore_crt:
            parser.error("--onecore-crt is only used for Scarlett")
        config = load_config(args.desktop_config)
        devices = []
        out.parent.mkdir(parents=True, exist_ok=True)
        for adapter in config["adapters"]:
            with TemporaryDirectory(dir=out.parent) as temp:
                work = Path(temp)
                shader_header(work, [config["dxc"]], scarlett=False)
                source = work / SOURCE.name
                shutil.copyfile(SOURCE, source)
                guest(source, work, adapter, config, None)
                devices.extend(json.loads((work / "membership.json").read_text())["devices"])
        out.write_text(json.dumps({"format": "pixel-wave-vcc-v1", "devices": devices}) + "\n")
        print(out)
        return

    if not args.onecore_crt:
        parser.error("Scarlett deployment requires --onecore-crt")
    kit = args.gdk_edition.resolve()
    out.mkdir(parents=True, exist_ok=True)
    runtime = args.onecore_crt.resolve()
    if not (runtime / "vcruntime140.dll").is_file():
        parser.error("--onecore-crt must contain the x64 OneCore runtime DLLs")
    compiler = str(kit / "GXDK/bin/Scarlett/dxc.exe")
    tools = Toolchain()
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        shader_header(work, [compiler] if os.name == "nt" else ["wine", compiler], scarlett=True)
        includes = [work, kit / "xbox/include", kit / "xbox/include/gen9"]
        obj = tools.compile(SOURCE, work, "/MD", "/D_GAMING_XBOX", "/D_GAMING_XBOX_SCARLETT",
                            "/DWINAPI_FAMILY=WINAPI_FAMILY_GAMES", "/D_CRT_USE_WINAPI_PARTITION_APP", includes=includes)
        subprocess.run([tools.linker, "/nologo", "/machine:x64", "/subsystem:windows", "/incremental:no",
                        "/nodefaultlib:kernel32.lib", *tools.libraries,
                        f"/libpath:{kit / 'xbox/lib/gen9'}", f"/libpath:{kit / 'xbox/lib/x64'}",
                        obj, "d3d12_xs.lib", "xgameruntime.lib", "xgameplatform.lib",
                        f"/out:{out / 'WaveCapture.exe'}"], cwd=work, check=True)
    for dll in runtime.glob("*.dll"):
        shutil.copyfile(dll, out / dll.name)
    # Use the Game OS from the same edition as the embedded shader objects.
    shutil.copyfile(kit / "xbox/redist/GameOS.Xvd", out / "GameOS.xvd")
    for size in (44, 100, 150, 480):
        (out / f"logo{size}.png").write_bytes(solid_png(size, size, (34, 48, 64)))
    (out / "splash.png").write_bytes(solid_png(1920, 1080, (34, 48, 64)))
    (out / "MicrosoftGame.config").write_text(
        '<Game configVersion="1">\n'
        '  <Identity Name="TuxBox.WaveCapture" Publisher="CN=TuxBox" Version="1.0.0.0"/>\n'
        '  <ShellVisuals DefaultDisplayName="TuxBox Pixel Wave Capture" PublisherDisplayName="TuxBox" '
        'StoreLogo="logo100.png" Square44x44Logo="logo44.png" Square150x150Logo="logo150.png" '
        'Square480x480Logo="logo480.png" SplashScreenImage="splash.png" BackgroundColor="#223040"/>\n'
        '  <ExecutableList><Executable Name="WaveCapture.exe" Id="WaveCapture" '
        'TargetDeviceFamily="Scarlett"/></ExecutableList>\n</Game>\n')
    print(out / "WaveCapture.exe")


if __name__ == "__main__":
    main()
